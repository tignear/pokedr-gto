#!/usr/bin/env python3
"""Train `PDRCR003` (`DeepSetsPlanCriticNet`) on `PDRCRD03` datasets.

Architecture:
  1. **Role-Aligned 16-Bin Equity/Volatility 1D-Conv State Tower**:
     - `profile [B, 4, 16]` (`[hero_mass, vil_mass, hero_vol, vil_vol]`) ->
       `Conv1d(4 -> prof_ch, k=3, pad=1) -> SiLU -> Conv1d(prof_ch -> prof_ch, k=3, pad=1) -> SiLU -> [mean, max]`
     - Concat with standardized `122`-dim canonicalized base state features ->
       `MLP(122 + 2*prof_ch -> h1 -> h2 (+res) -> embed_dim)` -> `(h_s, vc_logit)`.
  2. **Permutation-Invariant DeepSets Candidate Tower** (ZERO multi-raise truncation!):
     - `BetSetEncoder(12 -> cand_h -> cand_h)` over variable-length bet elements -> masked `[sum, max]`
     - `RaiseSetEncoder(8 -> cand_h -> cand_h)` over variable-length raise elements -> masked `[sum, max]`
     - Concat `[bet_sum, bet_max, raise_sum, raise_max, meta(12)]` -> `MLP -> h_c`.
  3. **Diff-Interaction Head**: `[h_s * h_c, h_s - h_c] -> inter_h -> 1` (ZERO unconditioned `h_c` bypass).
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PDRCRD3_MAGIC = b"PDRCRD03"
PDRCR3_MAGIC = b"PDRCR003"

BASE_STATE_DIM = 122
PROFILE_CH = 4
PROFILE_BINS = 16
PROFILE_DIM = PROFILE_CH * PROFILE_BINS  # 64
STATE_TOTAL_DIM = BASE_STATE_DIM + PROFILE_DIM  # 186

MAX_BETS = 4
MAX_RAISES = 4
BET_ELEM_DIM = 12
RAISE_ELEM_DIM = 8
META_DIM = 12
CAND_FLAT_DIM = 1 + MAX_BETS * BET_ELEM_DIM + 1 + MAX_RAISES * RAISE_ELEM_DIM + META_DIM  # 94


def load_pdrcrd3(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    if raw[:8] != PDRCRD3_MAGIC:
        raise ValueError(f"bad magic {raw[:8]!r}, expected {PDRCRD3_MAGIC!r}")
    n_groups, state_dim, cand_flat_dim = struct.unpack_from("<III", raw, 8)
    if state_dim != STATE_TOTAL_DIM or cand_flat_dim != CAND_FLAT_DIM:
        raise ValueError(
            f"incompatible PDRCRD03 dims state_dim={state_dim} cand_flat_dim={cand_flat_dim} "
            f"(expected {STATE_TOTAL_DIM}, {CAND_FLAT_DIM})"
        )
    off = 20
    base_states = np.zeros((n_groups, BASE_STATE_DIM), dtype=np.float32)
    profiles = np.zeros((n_groups, PROFILE_CH, PROFILE_BINS), dtype=np.float32)
    streets = np.zeros(n_groups, dtype=np.float32)
    vc_flags = np.zeros(n_groups, dtype=np.float32)
    cands_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    max_c = 0
    row_stride = cand_flat_dim + 2
    for g in range(n_groups):
        st_all = np.frombuffer(raw, dtype="<f4", count=state_dim, offset=off)
        off += state_dim * 4
        base_states[g] = st_all[:BASE_STATE_DIM]
        profiles[g] = st_all[BASE_STATE_DIM:].reshape(PROFILE_CH, PROFILE_BINS)
        st, vc = struct.unpack_from("<ff", raw, off)
        off += 8
        streets[g] = st
        vc_flags[g] = vc
        (nc,) = struct.unpack_from("<I", raw, off)
        off += 4
        max_c = max(max_c, nc)
        block = np.frombuffer(raw, dtype="<f4", count=nc * row_stride, offset=off).reshape(nc, row_stride)
        off += nc * row_stride * 4
        cands_list.append(block[:, :cand_flat_dim].copy())
        scores_list.append(block[:, cand_flat_dim + 1].copy())

    cands = np.zeros((n_groups, max_c, cand_flat_dim), dtype=np.float32)
    scores = np.zeros((n_groups, max_c), dtype=np.float32)
    valid = np.zeros((n_groups, max_c), dtype=np.bool_)
    for g in range(n_groups):
        nc = len(scores_list[g])
        cands[g, :nc] = cands_list[g]
        scores[g, :nc] = scores_list[g]
        valid[g, :nc] = True
    return base_states, profiles, streets, vc_flags, cands, scores, valid


def load_pdrcrd3_many(paths: list[Path]):
    parts = [load_pdrcrd3(p) for p in paths]
    max_c = max(p[4].shape[1] for p in parts)
    base_states = np.concatenate([p[0] for p in parts], axis=0)
    profiles = np.concatenate([p[1] for p in parts], axis=0)
    streets = np.concatenate([p[2] for p in parts], axis=0)
    vc_flags = np.concatenate([p[3] for p in parts], axis=0)
    shard_ids = np.concatenate([np.full(len(p[0]), i, dtype=np.int64) for i, p in enumerate(parts)], axis=0)
    n_tot = len(base_states)
    cands = np.zeros((n_tot, max_c, CAND_FLAT_DIM), dtype=np.float32)
    scores = np.zeros((n_tot, max_c), dtype=np.float32)
    valid = np.zeros((n_tot, max_c), dtype=np.bool_)
    cur = 0
    for p in parts:
        k = len(p[0])
        m = p[4].shape[1]
        cands[cur : cur + k, :m] = p[4]
        scores[cur : cur + k, :m] = p[5]
        valid[cur : cur + k, :m] = p[6]
        cur += k
    return base_states, profiles, streets, vc_flags, cands, scores, valid, shard_ids


class DeepSetsPlanCriticNet(nn.Module):
    def __init__(
        self,
        base_dim: int = BASE_STATE_DIM,
        prof_ch: int = 32,
        h1: int = 192,
        h2: int = 192,
        embed_dim: int = 96,
        cand_h: int = 64,
        inter_h: int = 96,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.base_dim = base_dim
        self.prof_ch = prof_ch
        self.h1 = h1
        self.h2 = h2
        self.embed_dim = embed_dim
        self.cand_h = cand_h
        self.inter_h = inter_h

        self.prof_c1 = nn.Conv1d(PROFILE_CH, prof_ch, kernel_size=3, padding=1)
        self.prof_c2 = nn.Conv1d(prof_ch, prof_ch, kernel_size=3, padding=1)

        s_in = base_dim + 2 * prof_ch
        self.s_fc1 = nn.Linear(s_in, h1)
        self.s_fc2 = nn.Linear(h1, h2)
        self.s_fc3 = nn.Linear(h2, embed_dim)
        self.vc_head = nn.Linear(embed_dim, 1)

        self.bet_fc1 = nn.Linear(BET_ELEM_DIM, cand_h)
        self.bet_fc2 = nn.Linear(cand_h, cand_h)
        self.raise_fc1 = nn.Linear(RAISE_ELEM_DIM, cand_h)
        self.raise_fc2 = nn.Linear(cand_h, cand_h)

        cf_in = 4 * cand_h + META_DIM
        self.cf_fc1 = nn.Linear(cf_in, cand_h)
        self.cf_fc2 = nn.Linear(cand_h, embed_dim)

        self.i_fc1 = nn.Linear(2 * embed_dim, inter_h)
        self.i_out = nn.Linear(inter_h, 1)
        self.drop = nn.Dropout(dropout)

    def encode_state(self, base_norm: torch.Tensor, profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # profile: [B, 4, 16]
        p = F.silu(self.prof_c1(profile))
        p = F.silu(self.prof_c2(p))
        prof_emb = torch.cat([p.mean(dim=-1), p.max(dim=-1).values], dim=-1)  # [B, 2*prof_ch]
        x = torch.cat([base_norm, prof_emb], dim=-1)
        z1 = self.drop(F.silu(self.s_fc1(x)))
        z2 = self.drop(F.silu(self.s_fc2(z1)))
        if self.h2 == self.h1:
            z2 = z2 + z1
        hs = F.silu(self.s_fc3(z2))
        vc_logit = self.vc_head(hs).squeeze(-1)
        return hs, vc_logit

    def forward(
        self,
        base_norm: torch.Tensor,  # [B, 122]
        profile: torch.Tensor,    # [B, 4, 16]
        cands_flat: torch.Tensor, # [B, M, 94]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hs, vc_logit = self.encode_state(base_norm, profile)  # [B, D]
        bsz, n_c, _ = cands_flat.shape
        dev = cands_flat.device

        # Unpack flat candidates
        n_bets = cands_flat[..., 0].round().long()  # [B, M]
        b_off = 1
        b_end = b_off + MAX_BETS * BET_ELEM_DIM
        bets = cands_flat[..., b_off:b_end].view(bsz, n_c, MAX_BETS, BET_ELEM_DIM)

        n_raises = cands_flat[..., b_end].round().long()  # [B, M]
        r_off = b_end + 1
        r_end = r_off + MAX_RAISES * RAISE_ELEM_DIM
        raises = cands_flat[..., r_off:r_end].view(bsz, n_c, MAX_RAISES, RAISE_ELEM_DIM)
        meta = cands_flat[..., r_end : r_end + META_DIM]

        idx_b = torch.arange(MAX_BETS, device=dev).view(1, 1, MAX_BETS)
        mask_b = idx_b < n_bets.unsqueeze(-1)  # [B, M, 4]
        has_b = (n_bets > 0).unsqueeze(-1)     # [B, M, 1]

        hb = F.silu(self.bet_fc2(F.silu(self.bet_fc1(bets))))  # [B, M, 4, ch]
        mb_f = mask_b.unsqueeze(-1).to(hb.dtype)
        sum_b = (hb * mb_f).sum(dim=2)
        neg_inf = torch.full_like(hb, -1e9)
        max_b = torch.where(has_b, torch.where(mask_b.unsqueeze(-1), hb, neg_inf).max(dim=2).values, torch.zeros_like(sum_b))

        idx_r = torch.arange(MAX_RAISES, device=dev).view(1, 1, MAX_RAISES)
        mask_r = idx_r < n_raises.unsqueeze(-1)
        has_r = (n_raises > 0).unsqueeze(-1)

        hr = F.silu(self.raise_fc2(F.silu(self.raise_fc1(raises))))  # [B, M, 4, ch]
        mr_f = mask_r.unsqueeze(-1).to(hr.dtype)
        sum_r = (hr * mr_f).sum(dim=2)
        neg_inf_r = torch.full_like(hr, -1e9)
        max_r = torch.where(has_r, torch.where(mask_r.unsqueeze(-1), hr, neg_inf_r).max(dim=2).values, torch.zeros_like(sum_r))

        fused = torch.cat([sum_b, max_b, sum_r, max_r, meta], dim=-1)  # [B, M, 4*ch + 12]
        hc = F.silu(self.cf_fc2(F.silu(self.cf_fc1(fused))))           # [B, M, D]

        hs_exp = hs.unsqueeze(1).expand_as(hc)
        inter_in = torch.cat([hs_exp * hc, hs_exp - hc], dim=-1)
        q = self.i_out(F.silu(self.i_fc1(inter_in))).squeeze(-1)
        return q, vc_logit


def critic_loss(
    q: torch.Tensor,
    vc_logit: torch.Tensor,
    scores: torch.Tensor,
    valid: torch.Tensor,
    vc_flag: torch.Tensor,
    tau: float = 0.0025,
) -> tuple[torch.Tensor, dict[str, float]]:
    neg_inf = torch.full_like(q, -1e9)
    q_m = torch.where(valid, q, neg_inf)
    s_m = torch.where(valid, scores, neg_inf)

    target_probs = F.softmax(s_m / tau, dim=-1)
    log_pred_probs = F.log_softmax(q_m / tau, dim=-1)
    kl_elem = torch.where(
        valid,
        target_probs * (torch.log(target_probs.clamp_min(1e-9)) - log_pred_probs),
        torch.zeros_like(q),
    )
    loss_kl = kl_elem.sum(dim=-1).mean()

    vf = valid.float()
    cnt = vf.sum(dim=-1, keepdim=True).clamp_min(1.0)
    q_rel = q - (q * vf).sum(dim=-1, keepdim=True) / cnt
    s_rel = scores - (scores * vf).sum(dim=-1, keepdim=True) / cnt
    rel_scale = max(100.0, 0.25 / max(tau, 1e-5))
    rel_err = F.huber_loss(q_rel * rel_scale, s_rel * rel_scale, reduction="none", delta=1.0)
    loss_rel = (rel_err * vf).sum() / vf.sum().clamp_min(1.0)

    loss_vc = F.binary_cross_entropy_with_logits(vc_logit, vc_flag)
    total = loss_kl + 0.8 * loss_rel + 0.25 * loss_vc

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


def export_pdrcr3(
    model: DeepSetsPlanCriticNet,
    mean: np.ndarray,
    inv_std: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(PDRCR3_MAGIC)
        f.write(
            struct.pack(
                "<7I",
                model.base_dim,
                model.prof_ch,
                model.h1,
                model.h2,
                model.embed_dim,
                model.cand_h,
                model.inter_h,
            )
        )
        for arr in [
            mean,
            inv_std,
            model.prof_c1.weight.detach().cpu().numpy().ravel(),
            model.prof_c1.bias.detach().cpu().numpy().ravel(),
            model.prof_c2.weight.detach().cpu().numpy().ravel(),
            model.prof_c2.bias.detach().cpu().numpy().ravel(),
            model.s_fc1.weight.detach().cpu().numpy().ravel(),
            model.s_fc1.bias.detach().cpu().numpy().ravel(),
            model.s_fc2.weight.detach().cpu().numpy().ravel(),
            model.s_fc2.bias.detach().cpu().numpy().ravel(),
            model.s_fc3.weight.detach().cpu().numpy().ravel(),
            model.s_fc3.bias.detach().cpu().numpy().ravel(),
            model.vc_head.weight.detach().cpu().numpy().ravel(),
            model.vc_head.bias.detach().cpu().numpy().ravel(),
            model.bet_fc1.weight.detach().cpu().numpy().ravel(),
            model.bet_fc1.bias.detach().cpu().numpy().ravel(),
            model.bet_fc2.weight.detach().cpu().numpy().ravel(),
            model.bet_fc2.bias.detach().cpu().numpy().ravel(),
            model.raise_fc1.weight.detach().cpu().numpy().ravel(),
            model.raise_fc1.bias.detach().cpu().numpy().ravel(),
            model.raise_fc2.weight.detach().cpu().numpy().ravel(),
            model.raise_fc2.bias.detach().cpu().numpy().ravel(),
            model.cf_fc1.weight.detach().cpu().numpy().ravel(),
            model.cf_fc1.bias.detach().cpu().numpy().ravel(),
            model.cf_fc2.weight.detach().cpu().numpy().ravel(),
            model.cf_fc2.bias.detach().cpu().numpy().ravel(),
            model.i_fc1.weight.detach().cpu().numpy().ravel(),
            model.i_fc1.bias.detach().cpu().numpy().ravel(),
            model.i_out.weight.detach().cpu().numpy().ravel(),
            model.i_out.bias.detach().cpu().numpy().ravel(),
        ]:
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PDRCR003 DeepSetsPlanCriticNet on PDRCRD03")
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--street", choices=["all", "flop", "turn"], default="all")
    ap.add_argument("--prof-ch", type=int, default=32)
    ap.add_argument("--h1", type=int, default=192)
    ap.add_argument("--h2", type=int, default=192)
    ap.add_argument("--embed-dim", type=int, default=96)
    ap.add_argument("--cand-h", type=int, default=64)
    ap.add_argument("--inter-h", type=int, default=96)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--tau", type=float, default=0.0025)
    ap.add_argument("--select-by", choices=["regret", "loss"], default="regret")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    base_states, profiles, streets, vc_flags, cands, scores, valid, shard_ids = load_pdrcrd3_many(args.data)
    if args.street == "flop":
        keep = streets < 0.5
        base_states, profiles, streets, vc_flags, cands, scores, valid, shard_ids = (
            base_states[keep], profiles[keep], streets[keep], vc_flags[keep],
            cands[keep], scores[keep], valid[keep], shard_ids[keep],
        )
    elif args.street == "turn":
        keep = streets >= 0.5
        base_states, profiles, streets, vc_flags, cands, scores, valid, shard_ids = (
            base_states[keep], profiles[keep], streets[keep], vc_flags[keep],
            cands[keep], scores[keep], valid[keep], shard_ids[keep],
        )
    n = len(base_states)
    data_lbl = "+".join(p.name for p in args.data)
    print(
        f"Loaded {n} PDRCR003 critic groups (street={args.street}, {int(valid.sum())} cand rows, "
        f"max_M={cands.shape[1]}, tau={args.tau}) from {data_lbl}",
        flush=True,
    )

    n_pairs = n // 2
    perm = np.random.permutation(n_pairs)
    n_val = max(1, int(round(0.15 * n_pairs)))
    val_idx = np.concatenate([2 * perm[:n_val], 2 * perm[:n_val] + 1])
    tr_idx = np.concatenate([2 * perm[n_val:], 2 * perm[n_val:] + 1])

    mean = base_states[tr_idx].mean(axis=0).astype(np.float32)
    std = base_states[tr_idx].std(axis=0).astype(np.float32)
    inv_std = np.where(std > 1e-5, 1.0 / np.maximum(std, 1e-5), 1.0).astype(np.float32)

    s_tr = torch.from_numpy(np.clip((base_states[tr_idx] - mean) * inv_std, -8.0, 8.0)).to(dev)
    p_tr = torch.from_numpy(profiles[tr_idx]).to(dev)
    c_tr = torch.from_numpy(cands[tr_idx]).to(dev)
    y_tr = torch.from_numpy(scores[tr_idx]).to(dev)
    v_tr = torch.from_numpy(valid[tr_idx]).to(dev)
    vc_tr = torch.from_numpy(vc_flags[tr_idx]).to(dev)

    s_va = torch.from_numpy(np.clip((base_states[val_idx] - mean) * inv_std, -8.0, 8.0)).to(dev)
    p_va = torch.from_numpy(profiles[val_idx]).to(dev)
    c_va = torch.from_numpy(cands[val_idx]).to(dev)
    y_va = torch.from_numpy(scores[val_idx]).to(dev)
    v_va = torch.from_numpy(valid[val_idx]).to(dev)
    vc_va = torch.from_numpy(vc_flags[val_idx]).to(dev)
    st_va = torch.from_numpy(streets[val_idx]).to(dev)
    sh_va = torch.from_numpy(shard_ids[val_idx]).to(dev)

    model = DeepSetsPlanCriticNet(
        base_dim=BASE_STATE_DIM,
        prof_ch=args.prof_ch,
        h1=args.h1,
        h2=args.h2,
        embed_dim=args.embed_dim,
        cand_h=args.cand_h,
        inter_h=args.inter_h,
        dropout=args.dropout,
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DeepSetsPlanCriticNet params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_metric = float("inf")
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tr_idx), device=dev)
        for i in range(0, len(tr_idx), args.batch_size):
            idx = order[i : i + args.batch_size]
            opt.zero_grad()
            q, vc_l = model(s_tr[idx], p_tr[idx], c_tr[idx])
            loss, _ = critic_loss(q, vc_l, y_tr[idx], v_tr[idx], vc_tr[idx], tau=args.tau)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            q_va, vc_l_va = model(s_va, p_va, c_va)
            _, vm = critic_loss(q_va, vc_l_va, y_va, v_va, vc_va, tau=args.tau)
        metric = vm["loss"] if args.select_by == "loss" else vm["regret_mpot"]
        if metric < best_metric:
            best_metric = metric
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            print(
                f"  [PDRCR003 {args.street}] ep={ep:3d} val_loss={vm['loss']:.4f} "
                f"top1={100*vm['top1']:5.1f}% regret={vm['regret_mpot']:5.2f} mPot "
                f"rel_mae={vm['rel_mae_mpot']:5.2f} mPot",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        q_va, vc_l_va = model(s_va, p_va, c_va)
        for st_name, st_val in [("Flop", 0.0), ("Turn", 1.0)]:
            sel = (st_va - st_val).abs() < 0.5
            if sel.any():
                _, sm = critic_loss(
                    q_va[sel], vc_l_va[sel], y_va[sel], v_va[sel], vc_va[sel], tau=args.tau
                )
                print(
                    f"  [VAL PDRCR003 {st_name}] n={int(sel.sum())} top1={100*sm['top1']:5.1f}% "
                    f"regret={sm['regret_mpot']:5.2f} mPot rel_mae={sm['rel_mae_mpot']:5.2f} mPot",
                    flush=True,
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
                        f"regret={sm['regret_mpot']:5.2f} mPot rel_mae={sm['rel_mae_mpot']:5.2f} mPot",
                        flush=True,
                    )
    export_pdrcr3(model, mean, inv_std, args.out)
    print(f"Exported PDRCR003 ({args.out.stat().st_size} bytes) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
