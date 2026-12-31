#!/usr/bin/env python3
"""Phase 3B v3: Train Two-Tower Candidate-Scoring Critic Q_theta(s, T_H) (PDRCRD01 -> PDRCR001).

Trained directly on ALL evaluated Mode B candidates + diverse contrastive reference plans
using EV-regret-aligned losses:
  1. **EV-Temperature Listwise Softmax KL Loss** (`tau = 0.0025` = 2.5 mPot -> near-ties get
     soft 50/50 target while big EV mistakes get sharp gradients, ZERO coin-flip overfitting!)
  2. **Within-Spot Relative Score Huber Loss** (predicts exact `score_j - mean_score_s` in
     pot-fraction units, invariant to per-spot baseline EV!)
  3. **Auxiliary Villain Counter-Raise BCE Loss** on small-bet triggers.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PDRCRD_MAGIC = b"PDRCRD01"
PDRCRD2_MAGIC = b"PDRCRD02"
PDRCR_MAGIC = b"PDRCR001"
PDRCR2_MAGIC = b"PDRCR002"


def load_pdrcrd(
    path: Path,
    rescore_old_kappa_slot: float | None = None,
    rescore_new_kappa_slot: float | None = None,
    rescore_new_donk_kappa_slot: float | None = None,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    if raw[:8] == PDRCRD_MAGIC:
        is_v2 = False
    elif raw[:8] == PDRCRD2_MAGIC:
        is_v2 = True
    else:
        raise ValueError(f"bad magic {raw[:8]!r}, expected {PDRCRD_MAGIC!r} or {PDRCRD2_MAGIC!r}")
    n_groups, feat_dim, cand_dim = struct.unpack_from("<III", raw, 8)
    off = 20
    states = np.zeros((n_groups, feat_dim), dtype=np.float32)
    streets = np.zeros(n_groups, dtype=np.float32)
    vc_flags = np.zeros(n_groups, dtype=np.float32)
    cands_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    max_c = 0
    for g in range(n_groups):
        states[g] = np.frombuffer(raw, dtype="<f4", count=feat_dim, offset=off)
        off += feat_dim * 4
        st, vc = struct.unpack_from("<ff", raw, off)
        off += 8
        streets[g] = st
        vc_flags[g] = vc
        (nc,) = struct.unpack_from("<I", raw, off)
        off += 4
        max_c = max(max_c, nc)
        row_stride = cand_dim + 2
        block = np.frombuffer(raw, dtype="<f4", count=nc * row_stride, offset=off).reshape(nc, row_stride)
        off += nc * row_stride * 4
        cf = block[:, :cand_dim].copy()
        ev = block[:, cand_dim].copy()
        sc = block[:, cand_dim + 1].copy()
        if (
            is_v2
            and rescore_old_kappa_slot is not None
            and rescore_new_kappa_slot is not None
        ):
            nb = np.round(cf[:, 14] * 4.0)
            nr = np.maximum(1.0, np.round(cf[:, 16] * 6.0) - nb)
            slots = nb + 0.5 * np.maximum(0.0, nr - 1.0)
            ob_pen = np.maximum(0.0, (ev - sc) - rescore_old_kappa_slot * slots)
            if rescore_new_donk_kappa_slot is not None:
                is_donk = cf[:, 15] > 0.5
                new_ks = np.where(is_donk, rescore_new_donk_kappa_slot, rescore_new_kappa_slot)
            else:
                new_ks = rescore_new_kappa_slot
            sc = (ev - new_ks * slots - ob_pen).astype(np.float32)
        cands_list.append(cf)
        scores_list.append(sc)

    cands = np.zeros((n_groups, max_c, cand_dim), dtype=np.float32)
    scores = np.zeros((n_groups, max_c), dtype=np.float32)
    valid = np.zeros((n_groups, max_c), dtype=np.bool_)
    for g in range(n_groups):
        nc = len(scores_list[g])
        cands[g, :nc] = cands_list[g]
        scores[g, :nc] = scores_list[g]
        valid[g, :nc] = True
    return is_v2, states, streets, vc_flags, cands, scores, valid


def load_pdrcrd_many(
    paths: list[Path],
    rescore_old_kappa_slot: float | None = None,
    rescore_new_kappa_slot: float | None = None,
    rescore_new_donk_kappa_slot: float | None = None,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    parts = [
        load_pdrcrd(
            p,
            rescore_old_kappa_slot,
            rescore_new_kappa_slot,
            rescore_new_donk_kappa_slot,
        )
        for p in paths
    ]
    is_v2 = parts[0][0]
    feat_dim = parts[0][1].shape[1]
    cand_dim = parts[0][4].shape[2]
    max_c = max(p[4].shape[1] for p in parts)
    for idx, p in enumerate(parts):
        if p[0] != is_v2 or p[1].shape[1] != feat_dim or p[4].shape[2] != cand_dim:
            raise ValueError(f"incompatible critic shard {paths[idx]}")
    states = np.concatenate([p[1] for p in parts], axis=0)
    streets = np.concatenate([p[2] for p in parts], axis=0)
    vc_flags = np.concatenate([p[3] for p in parts], axis=0)
    shard_ids = np.concatenate(
        [np.full(len(p[1]), i, dtype=np.int64) for i, p in enumerate(parts)], axis=0
    )
    n_tot = len(states)
    cands = np.zeros((n_tot, max_c, cand_dim), dtype=np.float32)
    scores = np.zeros((n_tot, max_c), dtype=np.float32)
    valid = np.zeros((n_tot, max_c), dtype=np.bool_)
    cur = 0
    for p in parts:
        k = len(p[1])
        m = p[4].shape[1]
        cands[cur : cur + k, :m] = p[4]
        scores[cur : cur + k, :m] = p[5]
        valid[cur : cur + k, :m] = p[6]
        cur += k
    return is_v2, states, streets, vc_flags, cands, scores, valid, shard_ids


class PlanCriticNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        cand_dim: int,
        h1: int,
        h2: int,
        embed_dim: int,
        cand_h: int,
        inter_h: int,
        dropout: float,
        use_diff_interaction: bool = True,
    ) -> None:
        super().__init__()
        self.s_fc1 = nn.Linear(in_dim, h1)
        self.s_fc2 = nn.Linear(h1, h2)
        self.s_fc3 = nn.Linear(h2, embed_dim)
        self.vc_head = nn.Linear(embed_dim, 1)
        self.c_fc1 = nn.Linear(cand_dim, cand_h)
        self.c_fc2 = nn.Linear(cand_h, embed_dim)
        self.i_fc1 = nn.Linear(2 * embed_dim, inter_h)
        self.i_out = nn.Linear(inter_h, 1)
        self.drop = nn.Dropout(dropout)
        self.h1 = h1
        self.h2 = h2
        self.use_diff_interaction = use_diff_interaction

    def forward(self, states: torch.Tensor, cands: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z1 = self.drop(F.silu(self.s_fc1(states)))
        z2 = self.drop(F.silu(self.s_fc2(z1)))
        if self.h2 == self.h1:
            z2 = z2 + z1
        hs = F.silu(self.s_fc3(z2))  # [B, D]
        vc_logit = self.vc_head(hs).squeeze(-1)  # [B]

        hc = F.silu(self.c_fc2(F.silu(self.c_fc1(cands))))  # [B, M, D]
        hs_exp = hs.unsqueeze(1).expand_as(hc)
        if self.use_diff_interaction:
            # B2 fix: no unconditioned `hc` bypass!
            inter_in = torch.cat([hs_exp * hc, hs_exp - hc], dim=-1)  # [B, M, 2D]
        else:
            inter_in = torch.cat([hs_exp * hc, hc], dim=-1)  # [B, M, 2D]
        q = self.i_out(F.silu(self.i_fc1(inter_in))).squeeze(-1)  # [B, M]
        return q, vc_logit


def critic_loss(
    q: torch.Tensor,
    vc_logit: torch.Tensor,
    scores: torch.Tensor,
    valid: torch.Tensor,
    vc_flag: torch.Tensor,
    tau: float = 0.0025,
) -> tuple[torch.Tensor, dict[str, float]]:
    # Mask invalid candidate slots to -1e9 for softmax
    neg_inf = torch.full_like(q, -1e9)
    q_m = torch.where(valid, q, neg_inf)
    s_m = torch.where(valid, scores, neg_inf)

    # 1. EV-Temperature Listwise Softmax KL Loss (`p* = softmax(score / tau)` vs `softmax(q / tau)`)
    # Scale Q in pot-fraction units directly so Q and score share identical scale!
    target_probs = F.softmax(s_m / tau, dim=-1)
    log_pred_probs = F.log_softmax(q_m / tau, dim=-1)
    # Only average over valid slots (avoid 0 * -inf)
    kl_elem = torch.where(valid, target_probs * (torch.log(target_probs.clamp_min(1e-9)) - log_pred_probs), torch.zeros_like(q))
    loss_kl = kl_elem.sum(dim=-1).mean()

    # 2. Within-Spot Mean-Centered Relative Score Huber Loss (tau-calibrated scale so small
    #    envelope-theorem Flop margins receive crisp, well-conditioned regression gradients!)
    vf = valid.float()
    cnt = vf.sum(dim=-1, keepdim=True).clamp_min(1.0)
    q_rel = q - (q * vf).sum(dim=-1, keepdim=True) / cnt
    s_rel = scores - (scores * vf).sum(dim=-1, keepdim=True) / cnt
    rel_scale = max(100.0, 0.25 / max(tau, 1e-5))
    rel_err = F.huber_loss(q_rel * rel_scale, s_rel * rel_scale, reduction="none", delta=1.0)
    loss_rel = (rel_err * vf).sum() / vf.sum().clamp_min(1.0)

    # 3. Aux Villain small-bet counter-raise BCE
    loss_vc = F.binary_cross_entropy_with_logits(vc_logit, vc_flag)

    total = loss_kl + 0.8 * loss_rel + 0.25 * loss_vc

    # Diagnostics: Top-1 accuracy AND exact mean EV regret (in mPot!) of choosing argmax(Q)!
    best_true_score, best_true_idx = s_m.max(dim=-1)
    pred_idx = q_m.argmax(dim=-1)
    chosen_true_score = scores.gather(1, pred_idx.unsqueeze(1)).squeeze(1)
    regret_mpot = (best_true_score - chosen_true_score).clamp_min(0.0).mean() * 1000.0
    top1_acc = (pred_idx == best_true_idx).float().mean()
    return total, {
        "loss": float(total.item()),
        "top1": float(top1_acc.item()),
        "regret_mpot": float(regret_mpot.item()),
        "rel_mae_mpot": float((((q_rel - s_rel).abs() * vf).sum() / vf.sum().clamp_min(1.0)).item() * 1000.0),
    }


def export_pdrcr(
    model: PlanCriticNet,
    mean: np.ndarray,
    inv_std: np.ndarray,
    out_path: Path,
    is_v2: bool,
) -> None:
    in_dim = model.s_fc1.in_features
    cand_dim = model.c_fc1.in_features
    h1 = model.s_fc1.out_features
    h2 = model.s_fc2.out_features
    embed_dim = model.s_fc3.out_features
    cand_h = model.c_fc1.out_features
    inter_h = model.i_fc1.out_features
    magic = PDRCR2_MAGIC if is_v2 else PDRCR_MAGIC
    with out_path.open("wb") as f:
        f.write(magic)
        f.write(struct.pack("<IIIIIII", in_dim, cand_dim, h1, h2, embed_dim, cand_h, inter_h))
        for arr in [
            mean,
            inv_std,
            model.s_fc1.weight.detach().cpu().numpy().ravel(),
            model.s_fc1.bias.detach().cpu().numpy().ravel(),
            model.s_fc2.weight.detach().cpu().numpy().ravel(),
            model.s_fc2.bias.detach().cpu().numpy().ravel(),
            model.s_fc3.weight.detach().cpu().numpy().ravel(),
            model.s_fc3.bias.detach().cpu().numpy().ravel(),
            model.vc_head.weight.detach().cpu().numpy().ravel(),
            model.vc_head.bias.detach().cpu().numpy().ravel(),
            model.c_fc1.weight.detach().cpu().numpy().ravel(),
            model.c_fc1.bias.detach().cpu().numpy().ravel(),
            model.c_fc2.weight.detach().cpu().numpy().ravel(),
            model.c_fc2.bias.detach().cpu().numpy().ravel(),
            model.i_fc1.weight.detach().cpu().numpy().ravel(),
            model.i_fc1.bias.detach().cpu().numpy().ravel(),
            model.i_out.weight.detach().cpu().numpy().ravel(),
            model.i_out.bias.detach().cpu().numpy().ravel(),
        ]:
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Two-Tower Plan Critic Q_theta(s, T_H) (PDRCR001/PDRCR002)")
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--street", choices=["all", "flop", "turn"], default="all")
    ap.add_argument("--h1", type=int, default=160)
    ap.add_argument("--h2", type=int, default=160)
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--cand-h", type=int, default=64)
    ap.add_argument("--inter-h", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--tau", type=float, default=0.0025)
    ap.add_argument("--rescore-old-kappa-slot", type=float, default=None)
    ap.add_argument("--rescore-new-kappa-slot", type=float, default=None)
    ap.add_argument("--rescore-new-donk-kappa-slot", type=float, default=None)
    ap.add_argument("--select-by", choices=["regret", "loss"], default="regret")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    is_v2, states, streets, vc_flags, cands, scores, valid, shard_ids = load_pdrcrd_many(
        args.data,
        rescore_old_kappa_slot=args.rescore_old_kappa_slot,
        rescore_new_kappa_slot=args.rescore_new_kappa_slot,
        rescore_new_donk_kappa_slot=args.rescore_new_donk_kappa_slot,
    )
    if args.street == "flop":
        keep = streets < 0.5
        states, streets, vc_flags, cands, scores, valid, shard_ids = (
            states[keep], streets[keep], vc_flags[keep], cands[keep], scores[keep], valid[keep], shard_ids[keep]
        )
    elif args.street == "turn":
        keep = streets >= 0.5
        states, streets, vc_flags, cands, scores, valid, shard_ids = (
            states[keep], streets[keep], vc_flags[keep], cands[keep], scores[keep], valid[keep], shard_ids[keep]
        )
    n, feat_dim = states.shape
    cand_dim = cands.shape[2]
    fmt_lbl = "PDRCR002" if is_v2 else "PDRCR001"
    data_lbl = "+".join(p.name for p in args.data)
    print(
        f"Loaded {n} {fmt_lbl} critic groups (street={args.street}, {int(valid.sum())} cand rows, "
        f"state_dim={feat_dim}, cand_dim={cand_dim}, max_M={cands.shape[1]}, tau={args.tau}) from {data_lbl}"
    )

    n_pairs = n // 2
    perm = np.random.permutation(n_pairs)
    n_val = max(1, int(round(0.15 * n_pairs)))
    val_idx = np.concatenate([2 * perm[:n_val], 2 * perm[:n_val] + 1])
    tr_idx = np.concatenate([2 * perm[n_val:], 2 * perm[n_val:] + 1])

    mean = states[tr_idx].mean(axis=0).astype(np.float32)
    std = states[tr_idx].std(axis=0).astype(np.float32)
    inv_std = np.where(std > 1e-5, 1.0 / np.maximum(std, 1e-5), 1.0).astype(np.float32)

    s_tr = torch.from_numpy(np.clip((states[tr_idx] - mean) * inv_std, -8.0, 8.0)).to(dev)
    c_tr = torch.from_numpy(cands[tr_idx]).to(dev)
    y_tr = torch.from_numpy(scores[tr_idx]).to(dev)
    v_tr = torch.from_numpy(valid[tr_idx]).to(dev)
    vc_tr = torch.from_numpy(vc_flags[tr_idx]).to(dev)

    s_va = torch.from_numpy(np.clip((states[val_idx] - mean) * inv_std, -8.0, 8.0)).to(dev)
    c_va = torch.from_numpy(cands[val_idx]).to(dev)
    y_va = torch.from_numpy(scores[val_idx]).to(dev)
    v_va = torch.from_numpy(valid[val_idx]).to(dev)
    vc_va = torch.from_numpy(vc_flags[val_idx]).to(dev)
    st_va = torch.from_numpy(streets[val_idx]).to(dev)
    sh_va = torch.from_numpy(shard_ids[val_idx]).to(dev)

    model = PlanCriticNet(
        feat_dim,
        cand_dim,
        args.h1,
        args.h2,
        args.embed_dim,
        args.cand_h,
        args.inter_h,
        args.dropout,
        use_diff_interaction=is_v2,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_regret = float("inf")
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tr_idx), device=dev)
        for i in range(0, len(tr_idx), args.batch_size):
            idx = order[i : i + args.batch_size]
            opt.zero_grad()
            q, vc_l = model(s_tr[idx], c_tr[idx])
            loss, _ = critic_loss(q, vc_l, y_tr[idx], v_tr[idx], vc_tr[idx], tau=args.tau)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            q_va, vc_l_va = model(s_va, c_va)
            _, vm = critic_loss(q_va, vc_l_va, y_va, v_va, vc_va, tau=args.tau)
        metric = vm["loss"] if args.select_by == "loss" else vm["regret_mpot"]
        if metric < best_regret:
            best_regret = metric
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            print(
                f"  [{fmt_lbl} {args.street}] ep={ep:3d} val_loss={vm['loss']:.4f} "
                f"top1={100*vm['top1']:5.1f}% regret={vm['regret_mpot']:5.2f} mPot "
                f"rel_mae={vm['rel_mae_mpot']:5.2f} mPot"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        q_va, vc_l_va = model(s_va, c_va)
        for st_name, st_val in [("Flop", 0.0), ("Turn", 1.0)]:
            sel = (st_va - st_val).abs() < 0.5
            if sel.any():
                _, sm = critic_loss(
                    q_va[sel], vc_l_va[sel], y_va[sel], v_va[sel], vc_va[sel], tau=args.tau
                )
                print(
                    f"  [VAL {fmt_lbl} {st_name}] n={int(sel.sum())} top1={100*sm['top1']:5.1f}% "
                    f"regret={sm['regret_mpot']:5.2f} mPot rel_mae={sm['rel_mae_mpot']:5.2f} mPot"
                )
        if len(args.data) > 1:
            for si, sp in enumerate(args.data):
                sel = sh_va == si
                if sel.any():
                    _, sm = critic_loss(
                        q_va[sel], vc_l_va[sel], y_va[sel], v_va[sel], vc_va[sel], tau=args.tau
                    )
                    print(
                        f"  [VAL SHARD {sp.name}] n={int(sel.sum())} top1={100*sm['top1']:5.1f}% "
                        f"regret={sm['regret_mpot']:5.2f} mPot rel_mae={sm['rel_mae_mpot']:5.2f} mPot"
                    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_pdrcr(model, mean, inv_std, args.out, is_v2=is_v2)
    print(f"Exported {fmt_lbl} ({args.out.stat().st_size} bytes) -> {args.out}")


if __name__ == "__main__":
    main()
