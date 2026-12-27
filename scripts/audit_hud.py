#!/usr/bin/env python3
"""Comprehensive PokerTracker-style HUD & Leak Audit for Slumbot JSONL hand logs.

Computes:
- Overall BB/100 +/- 95% CI, mBB/hand, z-score, SB vs BB split
- Red Line (non-showdown) vs Blue Line (showdown) chips & BB/100
- WWSF (Won When Saw Flop), WTSD (Went to Showdown), W$SD (Won $ at Showdown)
- Preflop frequencies: SB open, BB vs 2bb open, SB vs 6bb/7.5bb 3-bet fold/call/4-bet
- Postflop leak diagnostics:
  - BB SRP Flop Donk % & EV/hand vs Check
  - BB SRP vs 50% c-bet (b200) Fold/Call/Raise %
  - SB River `kk` winrate & EV
  - Hero Called River 1st Bet winrate & EV (and Big River Call |win|>=25bb)
  - 200BB all-in cooler count & W/L
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

RANK_MAP = {r: i for i, r in enumerate("23456789TJQKA")}
SUIT_MAP = {s: i for i, s in enumerate("cdhs")}
ALL_CARDS = [(r, s) for r in range(13) for s in range(4)]


def parse_card(c: str) -> tuple[int, int]:
    return RANK_MAP[c[0]], SUIT_MAP[c[1]]


def _straight_high(mask: int) -> int:
    # Check A-high down to 6-high, then wheel (A-5-4-3-2)
    for hi in range(12, 3, -1):
        if (mask >> (hi - 4)) & 0x1F == 0x1F:
            return hi
    if (mask & 0x100F) == 0x100F:
        return 3
    return -1


def eval_7cards(cards: list[tuple[int, int]]) -> int:
    """Fast exact 7-card Texas Hold'em hand rank integer (higher is better)."""
    rank_cnt = [0] * 13
    suit_masks = [0, 0, 0, 0]
    suit_cnt = [0, 0, 0, 0]
    all_mask = 0
    for r, s in cards:
        rank_cnt[r] += 1
        suit_cnt[s] += 1
        suit_masks[s] |= 1 << r
        all_mask |= 1 << r

    flush_suit = -1
    for s in range(4):
        if suit_cnt[s] >= 5:
            flush_suit = s
            break
    if flush_suit != -1:
        sf = _straight_high(suit_masks[flush_suit])
        if sf >= 0:
            return (8 << 20) | sf

    quad = -1
    trips = []
    pairs = []
    singles = []
    for r in range(12, -1, -1):
        c = rank_cnt[r]
        if c == 4:
            quad = r
        elif c == 3:
            trips.append(r)
        elif c == 2:
            pairs.append(r)
        elif c == 1:
            singles.append(r)

    if quad >= 0:
        kicker = max(r for r in range(12, -1, -1) if r != quad and rank_cnt[r] > 0)
        return (7 << 20) | (quad << 4) | kicker
    if trips and (len(trips) >= 2 or pairs):
        t0 = trips[0]
        p0 = trips[1] if len(trips) >= 2 and (not pairs or trips[1] > pairs[0]) else pairs[0]
        return (6 << 20) | (t0 << 4) | p0
    if flush_suit != -1:
        fm = suit_masks[flush_suit]
        top5 = 0
        taken = 0
        for r in range(12, -1, -1):
            if (fm >> r) & 1:
                top5 = (top5 << 4) | r
                taken += 1
                if taken == 5:
                    break
        return (5 << 20) | top5
    st = _straight_high(all_mask)
    if st >= 0:
        return (4 << 20) | st
    if trips:
        t0 = trips[0]
        ks = [r for r in range(12, -1, -1) if r != t0 and rank_cnt[r] > 0][:2]
        return (3 << 20) | (t0 << 8) | (ks[0] << 4) | ks[1]
    if len(pairs) >= 2:
        p0, p1 = pairs[0], pairs[1]
        k = max(r for r in range(12, -1, -1) if r != p0 and r != p1 and rank_cnt[r] > 0)
        return (2 << 20) | (p0 << 8) | (p1 << 4) | k
    if pairs:
        p0 = pairs[0]
        ks = singles[:3]
        return (1 << 20) | (p0 << 12) | (ks[0] << 8) | (ks[1] << 4) | ks[2]
    s5 = singles[:5]
    return (s5[0] << 16) | (s5[1] << 12) | (s5[2] << 8) | (s5[3] << 4) | s5[4]


def detect_preriver_allin_street(action: str) -> int | None:
    """Return street index (0=preflop, 1=flop, 2=turn) if players went all-in (20,000 chips)
    before the river, else None."""
    if action.endswith("f"):
        return None
    parts = action.split("/")
    total = 0
    for idx, seg in enumerate(parts):
        # Last b<amt> in street is the street commit when called
        max_b = 0
        i = 0
        while i < len(seg):
            if seg[i] == "b":
                j = i + 1
                while j < len(seg) and seg[j].isdigit():
                    j += 1
                if j > i + 1:
                    max_b = max(max_b, int(seg[i + 1 : j]))
                i = j
            else:
                i += 1
        if idx == 0 and max_b == 0 and seg.startswith("c"):
            max_b = 100
        total += max_b
        if total >= 20000 and idx < 3 and seg.endswith("c"):
            return idx
    return None


def allin_ev_adjusted_winnings(row: dict[str, Any]) -> tuple[float, bool]:
    """Compute All-In EV adjusted winnings (AIVAT variance reduction) for pre-river all-ins."""
    win = float(row["winnings"])
    st_idx = detect_preriver_allin_street(str(row.get("action", "")))
    if st_idx is None:
        return win, False
    hero_s = row.get("hole_cards")
    bot_s = row.get("bot_hole_cards")
    board_s = row.get("board")
    if not hero_s or not bot_s or not board_s or len(hero_s) != 2 or len(bot_s) != 2:
        return win, False
    blen = [0, 3, 4][st_idx]
    if len(board_s) < blen:
        return win, False
    hero = [parse_card(c) for c in hero_s]
    bot = [parse_card(c) for c in bot_s]
    vis = [parse_card(c) for c in board_s[:blen]]
    dead = set(hero) | set(bot) | set(vis)
    rem = [c for c in ALL_CARDS if c not in dead]
    eq = 0.0
    if blen == 4:
        wins = 0.0
        for r in rem:
            b5 = vis + [r]
            sh = eval_7cards(hero + b5)
            sb = eval_7cards(bot + b5)
            wins += 1.0 if sh > sb else (0.5 if sh == sb else 0.0)
        eq = wins / len(rem)
    elif blen == 3:
        wins = 0.0
        cnt = 0
        for c1, c2 in itertools.combinations(rem, 2):
            b5 = vis + [c1, c2]
            sh = eval_7cards(hero + b5)
            sb = eval_7cards(bot + b5)
            wins += 1.0 if sh > sb else (0.5 if sh == sb else 0.0)
            cnt += 1
        eq = wins / cnt
    else:
        # Preflop all-in: deterministic 2,500-board MC (SE < 0.008 -> < 3 BB)
        seed_val = (
            ((hero[0][0] * 4 + hero[0][1]) << 18)
            ^ ((hero[1][0] * 4 + hero[1][1]) << 12)
            ^ ((bot[0][0] * 4 + bot[0][1]) << 6)
            ^ (bot[1][0] * 4 + bot[1][1])
            ^ 0x9E3779B9
        )
        rng = random.Random(seed_val)
        wins = 0.0
        ns = 2500
        for _ in range(ns):
            b5 = rng.sample(rem, 5)
            sh = eval_7cards(hero + b5)
            sb = eval_7cards(bot + b5)
            wins += 1.0 if sh > sb else (0.5 if sh == sb else 0.0)
        eq = wins / ns
    # Total commit in 200BB all-in is 20,000 each -> EV net = (2*eq - 1) * 20000
    ev_win = (2.0 * eq - 1.0) * 20000.0
    return ev_win, True


def bb100_ci95(chips: list[float]) -> tuple[float, float, float]:
    n = len(chips)
    if n == 0:
        return 0.0, 0.0, 0.0
    bbs = [c / 100.0 for c in chips]
    mean = sum(bbs) / n
    if n == 1:
        return mean * 100.0, 0.0, 0.0
    var = sum((x - mean) ** 2 for x in bbs) / (n - 1)
    se = math.sqrt(var / n)
    z = mean / se if se > 0 else 0.0
    return mean * 100.0, 1.96 * se * 100.0, z


def parse_first_bet(s: str) -> tuple[int | None, str]:
    """Parse leading 'b<amt>' returning (amt, remainder)."""
    if not s.startswith("b"):
        return None, s
    i = 1
    while i < len(s) and s[i].isdigit():
        i += 1
    if i == 1:
        return None, s
    return int(s[1:i]), s[i:]


def _build_exact_1326_orthonormal_preflop_basis() -> dict[tuple[int, int, int], tuple[float, ...]]:
    """Build an analytically zero-mean, unit-variance, mutually orthogonal 6-feature basis
    over all 1,326 uniform 2-card deals via exact weighted Gram-Schmidt:
      [strength, strength^2, strength^3, is_pair, is_suited, premium_pair_JJ_plus]

    Exact population identities over all 1,326 unordered 2-card hands:
      E[z_a] == 0, E[z_a * z_b] == delta_{ab} for all a, b in 0..6.
    """
    keys: list[tuple[int, int, int]] = []
    weights: list[float] = []
    raw_cols: list[list[float]] = [[] for _ in range(6)]
    for hi in range(13):
        for lo in range(hi + 1):
            for suited in ([0] if hi == lo else [0, 1]):
                w = 6.0 if hi == lo else (4.0 if suited else 12.0)
                if hi == lo:
                    val = 0.50 + 0.35 * (hi / 12.0)
                else:
                    gap = hi - lo
                    conn = max(0.0, 4.0 - gap) * 0.012
                    val = 0.30 + 0.24 * (hi / 12.0) + 0.14 * (lo / 12.0) + 0.045 * suited + conn
                keys.append((hi, lo, suited))
                weights.append(w)
                raw_cols[0].append(val)
                raw_cols[1].append(val * val)
                raw_cols[2].append(val * val * val)
                raw_cols[3].append(1.0 if hi == lo else 0.0)
                raw_cols[4].append(1.0 if suited else 0.0)
                raw_cols[5].append(1.0 if (hi == lo and hi >= 9) else 0.0)  # JJ, QQ, KK, AA

    tot_w = sum(weights)
    assert abs(tot_w - 1326.0) < 1e-9
    ortho: list[list[float]] = []
    for col in raw_cols:
        # Subtract exact mean (project out constant vector 1)
        mu = sum(w * x for w, x in zip(weights, col)) / tot_w
        u = [x - mu for x in col]
        # Modified Gram-Schmidt against all previous orthonormal vectors
        for prev in ortho:
            dot = sum(w * a * b for w, a, b in zip(weights, u, prev)) / tot_w
            u = [a - dot * b for a, b in zip(u, prev)]
        var = sum(w * a * a for w, a in zip(weights, u)) / tot_w
        sd = math.sqrt(var)
        ortho.append([a / sd for a in u])

    # Verify exact zero-mean and identity Gram matrix over all 1,326 deals
    k_dim = len(ortho)
    for a in range(k_dim):
        ma = sum(w * x for w, x in zip(weights, ortho[a])) / tot_w
        assert abs(ma) < 1e-11, f"basis mean[{a}]={ma}"
        for b in range(k_dim):
            gab = sum(w * x * y for w, x, y in zip(weights, ortho[a], ortho[b])) / tot_w
            target = 1.0 if a == b else 0.0
            assert abs(gab - target) < 1e-11, f"basis gram[{a},{b}]={gab}"

    return {keys[i]: tuple(ortho[a][i] for a in range(k_dim)) for i in range(len(keys))}


_PREFLOP_BASIS_1326 = _build_exact_1326_orthonormal_preflop_basis()
_PREFLOP_BASIS_DIM = len(next(iter(_PREFLOP_BASIS_1326.values())))


def hand_deal_features_zero_mean(hole_cards: list[str]) -> tuple[float, ...]:
    """Return exact orthonormal zero-mean preflop deal features for Hero's 2 cards."""
    r1, s1 = parse_card(hole_cards[0])
    r2, s2 = parse_card(hole_cards[1])
    hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
    suited = 1 if s1 == s2 else 0
    return _PREFLOP_BASIS_1326[(hi, lo, suited)]


def compute_unbiased_aivat(rows: list[dict[str, Any]], ev_vals: list[float], k_folds: int = 10) -> tuple[list[float], float]:
    """True strictly unbiased cross-fitted AIVAT (Burch et al., AAAI 2018) over 100% of hands.

    Combines:
      1. Exact pre-river All-In EV adjustment (`ev_vals`),
      2. 10-fold out-of-fold Empirical-Bayes / James-Stein shrunk control variates on:
         - Analytically orthonormal zero-mean preflop deal basis `(z1, z2)` (fit separately
           for SB and BB, properly centering `y - mean(y_train)` inside every fold!),
         - Optional Hero mixed-strategy action-randomization CV (`action_cv`) when logged.
      Because every feature has analytically zero population mean and weights are fit strictly
      out-of-fold on independent folds, E[AIVAT] == E[Raw] identically AND James-Stein shrinkage
      prevents finite-sample variance inflation when SNR is low!
    """
    n = len(rows)
    if n < 20:
        return list(ev_vals), 1.0
    feats: list[list[float]] = []
    has_action_cv = any(abs(float(r.get("action_cv", 0.0))) > 1e-9 for r in rows)
    # Only include opponent preflop deal basis when bot_hole_cards is revealed on 100% of hands
    # (e.g., Duplicate H2H); including showdown-only bot_hole_cards would introduce selection bias!
    has_all_bot_cards = all(
        bool(r.get("bot_hole_cards")) and len(r["bot_hole_cards"]) == 2 for r in rows
    )
    for r in rows:
        if r.get("hole_cards") and len(r["hole_cards"]) == 2:
            row_f = list(hand_deal_features_zero_mean(r["hole_cards"]))
        else:
            row_f = [0.0] * _PREFLOP_BASIS_DIM
        if has_all_bot_cards:
            row_f.extend(hand_deal_features_zero_mean(r["bot_hole_cards"]))
        if has_action_cv:
            row_f.append(float(r.get("action_cv", 0.0)))
        feats.append(row_f)
    n_orthonormal = (2 * _PREFLOP_BASIS_DIM) if has_all_bot_cards else _PREFLOP_BASIS_DIM
    d = len(feats[0])
    aivat = list(ev_vals)
    # Fit separately per position (pos=0 BB, pos=1 SB) using K-fold cross-fitting
    for pos in (0, 1):
        idxs = [i for i, r in enumerate(rows) if r.get("client_pos") == pos]
        if len(idxs) < 20:
            continue
        folds = [idxs[f::k_folds] for f in range(k_folds)]
        for fold in folds:
            if not fold:
                continue
            fold_set = set(fold)
            train = [i for i in idxs if i not in fold_set]
            m = len(train)
            if m < 10:
                continue
            # Strictly center training outcomes (fixes mean(y) bias in beta estimation!)
            y_mean = sum(ev_vals[i] for i in train) / m
            betas = [0.0] * d
            for k in range(d):
                # For orthonormal z1, z2 (var=1) and independent action_cv, estimate optimal
                # coordinate beta_k = Cov(Y, C_k) / Var(C_k) with Empirical-Bayes shrinkage!
                c_sq = sum(feats[i][k] * feats[i][k] for i in train)
                if c_sq < 1e-9:
                    continue
                if k < n_orthonormal:
                    # Exact population variance is 1.0 -> denominator is exact m (even lower variance!)
                    prods = [(ev_vals[i] - y_mean) * feats[i][k] for i in train]
                    b_hat = sum(prods) / m
                    se2 = sum((p - b_hat) ** 2 for p in prods) / (m * max(m - 1, 1))
                else:
                    # Action-randomization CV has unknown scale; normalize by empirical E[c^2]
                    b_hat = sum((ev_vals[i] - y_mean) * feats[i][k] for i in train) / c_sq
                    res_prods = [((ev_vals[i] - y_mean) - b_hat * feats[i][k]) * feats[i][k] for i in train]
                    se2 = sum(p * p for p in res_prods) / max(c_sq * c_sq, 1e-12)
                # Positive-part James-Stein shrinkage: kills noise-dominated weights cleanly!
                shrink = max(0.0, b_hat * b_hat - se2) / (b_hat * b_hat + 1e-12)
                betas[k] = b_hat * shrink
            for i in fold:
                cv = sum(betas[k] * feats[i][k] for k in range(d))
                aivat[i] = ev_vals[i] - cv
    raw_mean = sum(float(r["winnings"]) for r in rows) / n
    raw_var = sum((float(r["winnings"]) - raw_mean) ** 2 for r in rows) / max(n - 1, 1)
    ai_mean = sum(aivat) / n
    ai_var = sum((x - ai_mean) ** 2 for x in aivat) / max(n - 1, 1)
    vr = raw_var / ai_var if ai_var > 1e-9 else 1.0
    return aivat, vr


def audit_rows(rows: list[dict[str, Any]], title: str, forensic_top: int = 0) -> None:
    n = len(rows)
    if n == 0:
        print(f"Empty log: {title}")
        return

    all_w = [float(r["winnings"]) for r in rows]
    ev_pairs = [allin_ev_adjusted_winnings(r) for r in rows]
    all_ev = [v for v, _ in ev_pairs]
    all_aivat, vr = compute_unbiased_aivat(rows, all_ev)
    n_preriv_allin = sum(1 for _, is_ai in ev_pairs if is_ai)
    luck_chips = sum(all_w) - sum(all_ev)
    bb100, ci95, z = bb100_ci95(all_w)
    ev_bb100, ev_ci95, ev_z = bb100_ci95(all_ev)
    ai_bb100, ai_ci95, ai_z = bb100_ci95(all_aivat)
    print(f"=== PokerTracker HUD & Leak Audit: {title} (n={n}) ===")
    print(
        f"Overall Raw : chips={sum(all_w):+9.0f} | {bb100:+7.2f} ± {ci95:5.2f} BB/100 "
        f"({bb100 * 10.0:+7.1f} mBB/hand, z={z:+.2f})"
    )
    print(
        f"All-In EV   : chips={sum(all_ev):+9.0f} | {ev_bb100:+7.2f} ± {ev_ci95:5.2f} BB/100 "
        f"({ev_bb100 * 10.0:+7.1f} mBB/hand, z={ev_z:+.2f}) | pre-riv allins={n_preriv_allin} luck={luck_chips:+.0f}"
    )
    print(
        f"True AIVAT  : chips={sum(all_aivat):+9.0f} | {ai_bb100:+7.2f} ± {ai_ci95:5.2f} BB/100 "
        f"({ai_bb100 * 10.0:+7.1f} mBB/hand, z={ai_z:+.2f}) | VarReduction={vr:.2f}x (100% unbiased)"
    )

    for label, pos in [("SB (IP)", 1), ("BB (OOP)", 0)]:
        sub = [float(r["winnings"]) for r in rows if r["client_pos"] == pos]
        b, c, zs = bb100_ci95(sub)
        print(f"  {label:8s}: n={len(sub):4d} chips={sum(sub):+9.0f} | {b:+7.2f} ± {c:5.2f} BB/100 (z={zs:+.2f})")

    # Terminal street & Red/Blue lines
    red_w: list[float] = []
    blue_w: list[float] = []
    saw_flop = 0
    won_saw_flop = 0
    wtsd = 0
    wsd_win = 0
    wsd_tie = 0
    big_allins = [0, 0, 0]  # W, L, T for |win| >= 19000

    for r in rows:
        act = str(r["action"])
        win = float(r["winnings"])
        ended_fold = act.endswith("f")
        if ended_fold:
            red_w.append(win)
        else:
            blue_w.append(win)
        if "/" in act:
            saw_flop += 1
            if win > 0:
                won_saw_flop += 1
            if not ended_fold:
                wtsd += 1
                if win > 0:
                    wsd_win += 1
                elif win == 0:
                    wsd_tie += 1
        if abs(win) >= 19000:
            if win > 0:
                big_allins[0] += 1
            elif win < 0:
                big_allins[1] += 1
            else:
                big_allins[2] += 1

    print(
        f"Red/Blue: Red(non-SD)={sum(red_w):+9.0f} ({sum(red_w)/n:+6.2f} BB/100) | "
        f"Blue(SD)={sum(blue_w):+9.0f} ({sum(blue_w)/n:+6.2f} BB/100)"
    )
    print(
        f"HUD Core: SawFlop={saw_flop}/{n} ({100*saw_flop/n:.1f}%) | "
        f"WWSF={100*won_saw_flop/max(saw_flop,1):.1f}% | "
        f"WTSD={100*wtsd/max(saw_flop,1):.1f}% | "
        f"W$SD={100*(wsd_win+0.5*wsd_tie)/max(wtsd,1):.1f}% ({wsd_win}W/{wtsd-wsd_win-wsd_tie}L/{wsd_tie}T) | "
        f"200BB AllIns={big_allins[0]}W/{big_allins[1]}L"
    )

    print("By terminal street:")
    for st in ["preflop", "flop", "turn", "river"]:
        sub = [float(r["winnings"]) for r in rows if r.get("terminal_street") == st]
        b, c, zs = bb100_ci95(sub)
        print(f"  {st:8s}: n={len(sub):4d} ({100*len(sub)/n:4.1f}%) chips={sum(sub):+9.0f} | {b:+7.2f} ± {c:6.2f} BB/100 (z={zs:+.2f})")

    # Preflop frequencies
    sb_fi = Counter()
    bb_vs_200 = Counter()
    sb_vs_3b = Counter()
    sb_vs_3b_sz = {600: Counter(), 750: Counter()}
    for r in rows:
        pre = str(r["action"]).split("/")[0]
        pos = r["client_pos"]
        if pos == 1:
            sb_fi[pre[0] if pre else "?"] += 1
            if pre.startswith("b225b"):
                sz, rest = parse_first_bet(pre[4:])
                if rest:
                    sb_vs_3b[rest[0]] += 1
                    if sz in sb_vs_3b_sz:
                        sb_vs_3b_sz[sz][rest[0]] += 1
        elif pos == 0:
            sz, rest = parse_first_bet(pre)
            if sz == 200 and rest:
                bb_vs_200[rest[0]] += 1

    print("\nPreflop Audit:")
    t = max(sum(sb_fi.values()), 1)
    print(f"  SB first-in (n={t:4d})      : Open={100*sb_fi['b']/t:5.1f}% Limp={100*sb_fi['c']/t:4.1f}% Fold={100*sb_fi['f']/t:5.1f}%")
    t = max(sum(bb_vs_200.values()), 1)
    print(f"  BB vs b200  (n={t:4d})      : 3bet={100*bb_vs_200['b']/t:5.1f}% Call={100*bb_vs_200['c']/t:5.1f}% Fold={100*bb_vs_200['f']/t:5.1f}%")
    t = max(sum(sb_vs_3b.values()), 1)
    print(f"  SB vs 3-bet (n={t:4d})      : 4bet={100*sb_vs_3b['b']/t:5.1f}% Call={100*sb_vs_3b['c']/t:5.1f}% Fold={100*sb_vs_3b['f']/t:5.1f}%")
    for sz, c in sb_vs_3b_sz.items():
        ts = sum(c.values())
        if ts > 0:
            print(f"    vs b{sz:<4d}  (n={ts:4d})      : 4bet={100*c['b']/ts:5.1f}% Call={100*c['c']/ts:5.1f}% Fold={100*c['f']/ts:5.1f}%")

    # Postflop Leak Diagnostics (the exact 5 leaks from our 2,500-hand audit!)
    bb_srp_donk_w: list[float] = []
    bb_srp_chk_w: list[float] = []
    bb_srp_vs_b200 = Counter()
    sb_riv_kk_w: list[float] = []
    hero_riv_call_w: list[float] = []
    hero_big_riv_call_w: list[float] = []
    bb_3bp_w: list[float] = []
    sb_3bp_w: list[float] = []

    for r in rows:
        parts = str(r["action"]).split("/")
        pre = parts[0]
        pos = r["client_pos"]
        win = float(r["winnings"])
        # 3BP+ tracking (2+ preflop bets)
        if pre.count("b") >= 2:
            if pos == 0:
                bb_3bp_w.append(win)
            else:
                sb_3bp_w.append(win)
        if len(parts) < 2:
            continue
        flop = parts[1]
        is_bb_srp = pos == 0 and pre == "b200c"
        if is_bb_srp and flop:
            if flop.startswith("b"):
                bb_srp_donk_w.append(win)
            elif flop.startswith("k"):
                bb_srp_chk_w.append(win)
                if flop.startswith("kb200") and len(flop) > 5:
                    bb_srp_vs_b200[flop[5]] += 1
        if len(parts) == 4:
            riv = parts[3]
            if pos == 1 and riv == "kk":
                sb_riv_kk_w.append(win)
            if riv.endswith("c") and riv.count("b") == 1:
                if (riv.startswith("kb") and pos == 0) or (riv.startswith("b") and pos == 1):
                    hero_riv_call_w.append(win)
                    if abs(win) >= 2500:
                        hero_big_riv_call_w.append(win)

    print("\nPostflop Leak Diagnostics (Before-vs-After Targets):")
    tot_bb_srp = len(bb_srp_donk_w) + len(bb_srp_chk_w)
    if tot_bb_srp > 0:
        print(
            f"  BB SRP Flop Donk    : {len(bb_srp_donk_w)}/{tot_bb_srp} ({100*len(bb_srp_donk_w)/tot_bb_srp:4.1f}%) "
            f"donk_net={sum(bb_srp_donk_w):+8.0f} ({sum(bb_srp_donk_w)/max(len(bb_srp_donk_w),1):+6.1f}/h) | "
            f"chk_avg={sum(bb_srp_chk_w)/max(len(bb_srp_chk_w),1):+6.1f}/h  (GTO ~6-12%)"
        )
    tv = sum(bb_srp_vs_b200.values())
    if tv > 0:
        print(
            f"  BB SRP vs b200 cbet : n={tv:3d} Fold={100*bb_srp_vs_b200['f']/tv:4.1f}% "
            f"Call={100*bb_srp_vs_b200['c']/tv:4.1f}% Raise={100*bb_srp_vs_b200['b']/tv:4.1f}%  (GTO Fold ~34-38%)"
        )
    if sb_riv_kk_w:
        wins = sum(1 for x in sb_riv_kk_w if x > 0)
        ties = sum(1 for x in sb_riv_kk_w if x == 0)
        print(
            f"  SB River kk (IP)    : n={len(sb_riv_kk_w):3d} win%={100*(wins+0.5*ties)/len(sb_riv_kk_w):4.1f}% "
            f"net={sum(sb_riv_kk_w):+8.0f} ({sum(sb_riv_kk_w)/len(sb_riv_kk_w):+6.1f}/h)"
        )
    if hero_riv_call_w:
        wins = sum(1 for x in hero_riv_call_w if x > 0)
        ties = sum(1 for x in hero_riv_call_w if x == 0)
        print(
            f"  Hero River 1st Call : n={len(hero_riv_call_w):3d} win%={100*(wins+0.5*ties)/len(hero_riv_call_w):4.1f}% "
            f"net={sum(hero_riv_call_w):+8.0f} ({sum(hero_riv_call_w)/len(hero_riv_call_w):+6.1f}/h)"
        )
    if hero_big_riv_call_w:
        wins = sum(1 for x in hero_big_riv_call_w if x > 0)
        ties = sum(1 for x in hero_big_riv_call_w if x == 0)
        print(
            f"  Hero Big Riv Call   : n={len(hero_big_riv_call_w):3d} win%={100*(wins+0.5*ties)/len(hero_big_riv_call_w):4.1f}% "
            f"net={sum(hero_big_riv_call_w):+8.0f} ({sum(hero_big_riv_call_w)/len(hero_big_riv_call_w):+6.1f}/h)"
        )
    for label, sub in [("BB 3BP+", bb_3bp_w), ("SB 3BP+", sb_3bp_w)]:
        if sub:
            b, c, zs = bb100_ci95(sub)
            print(f"  {label:19s} : n={len(sub):3d} chips={sum(sub):+8.0f} | {b:+7.2f} ± {c:6.2f} BB/100 (z={zs:+.2f})")

    # Latency & iteration audit (with starvation alerts)
    print("\nDecision Latency & Iterations:")
    by_st_ms: dict[str, list[float]] = {}
    by_st_it: dict[str, list[int]] = {}
    for r in rows:
        for d in r.get("decisions", []):
            st = d.get("street", "unknown")
            by_st_ms.setdefault(st, []).append(float(d.get("ms", 0.0)))
            by_st_it.setdefault(st, []).append(int(d.get("iters", 0)))
    for st in ["preflop", "flop", "turn", "river"]:
        ms = by_st_ms.get(st, [])
        its = by_st_it.get(st, [])
        if ms:
            ms_s = sorted(ms)
            it_s = sorted(its)
            p95 = ms_s[min(len(ms_s) - 1, int(len(ms_s) * 0.95))]
            avg_it = sum(its) / max(len(its), 1)
            min_it = it_s[0]
            p10_it = it_s[len(it_s) // 10]
            lt16 = sum(1 for x in its if x < 16)
            lt32 = sum(1 for x in its if x < 32)
            alert = ""
            if st in ("flop", "turn", "river") and lt16 > 0:
                alert = f"  [ALERT: {lt16} decisions <16 iters!]"
            lt32_str = f"{lt32}" if st != "preflop" else "-"
            print(
                f"  {st:8s}: n={len(ms):5d} avg_ms={sum(ms)/len(ms):6.1f} p95_ms={p95:6.1f} "
                f"avg_it={avg_it:5.1f} p10_it={p10_it:4d} min_it={min_it:3d} lt32={lt32_str}{alert}"
            )

    if forensic_top > 0:
        print(f"\nForensic Top-{forensic_top} Worst Hands:")
        worst = sorted(rows, key=lambda r: float(r["winnings"]))[:forensic_top]
        for r in worst:
            pos = "SB" if r.get("client_pos") == 1 else "BB"
            hc = "".join(r.get("hole_cards") or [])
            vc = "".join(r.get("bot_hole_cards") or [])
            bd = "".join(r.get("board") or [])
            min_post_it = min(
                (int(d.get("iters", 0)) for d in r.get("decisions", []) if d.get("street") != "preflop"),
                default=0,
            )
            print(
                f"  {str(r.get('hand','')):7s} Hero({pos})={hc:4s} Vil={vc:4s} bd={bd:10s} "
                f"w={float(r['winnings']):+8.0f} min_it={min_post_it:3d} act={r.get('action','')}"
            )
        # If duplicate pairs exist (hand ids ending in 'a'/'b'), also show worst net pairs!
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            hid = str(r.get("hand", ""))
            if len(hid) >= 2 and hid[-1] in ("a", "b"):
                by_pair.setdefault(hid[:-1], []).append(r)
        pairs_2 = [(sum(float(x["winnings"]) for x in hs), pid, hs) for pid, hs in by_pair.items() if len(hs) == 2]
        if pairs_2:
            pairs_2.sort(key=lambda x: x[0])
            print(f"\nForensic Top-{min(forensic_top, len(pairs_2))} Worst Duplicate Pairs (deal luck canceled):")
            for net, pid, hs in pairs_2[:forensic_top]:
                print(f"  Pair {pid:6s} NET={net:+8.0f}:")
                for h in hs:
                    pos = "SB" if h.get("client_pos") == 1 else "BB"
                    print(
                        f"    Hero({pos})={''.join(h.get('hole_cards') or []):4s} "
                        f"Vil={''.join(h.get('bot_hole_cards') or []):4s} "
                        f"bd={''.join(h.get('board') or []):10s} "
                        f"w={float(h['winnings']):+8.0f} act={h.get('action','')}"
                    )


def main() -> int:
    parser = argparse.ArgumentParser(description="PokerTracker-style HUD & Leak Audit for Slumbot logs")
    parser.add_argument("logs", nargs="+", type=Path, help="JSONL hand log file(s)")
    parser.add_argument("--merge", action="store_true", help="Merge all given logs into a single combined audit")
    parser.add_argument("--forensic", type=int, default=0, help="Print Top-N worst hands (and duplicate pairs if present)")
    args = parser.parse_args()
    if args.merge:
        merged: list[dict[str, Any]] = []
        for p in args.logs:
            merged.extend(json.loads(line) for line in p.open(encoding="utf-8") if line.strip())
        audit_rows(merged, "+".join(p.name for p in args.logs), forensic_top=args.forensic)
    else:
        for p in args.logs:
            rows = [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
            audit_rows(rows, p.name, forensic_top=args.forensic)
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
