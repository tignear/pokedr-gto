#!/usr/bin/env python3
"""Process-isolated Duplicate 200BB HUNL H2H Arena driving two `pokedr-cli agent-stdio` binaries.

Supports exact apples-to-apples matches between different git commits/binaries (e.g., v3 vs frozen v2),
parallel workers across CPU cores, Slumbot-compatible JSONL hand logs (directly consumable by
`scripts/audit_hud.py`), paired duplicate variance reduction (exact 95% CI on duplicate pair deltas),
and per-street latency & PnL diagnostics.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import random
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = [r + s for r in RANKS for s in SUITS]
RANK_VAL = {r: i + 2 for i, r in enumerate(RANKS)}


def eval_5(cards: tuple[tuple[int, str], ...]) -> tuple[int, ...]:
    ranks = sorted((c[0] for c in cards), reverse=True)
    is_flush = cards[0][1] == cards[1][1] == cards[2][1] == cards[3][1] == cards[4][1]
    counts: dict[int, int] = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    is_straight = False
    straight_high = 0
    if len(groups) == 5:
        if ranks[0] - ranks[4] == 4:
            is_straight = True
            straight_high = ranks[0]
        elif ranks == [14, 5, 4, 3, 2]:
            is_straight = True
            straight_high = 5
    if is_flush and is_straight:
        return (8, straight_high)
    if groups[0][1] == 4:
        return (7, groups[0][0], groups[1][0])
    if groups[0][1] == 3 and groups[1][1] == 2:
        return (6, groups[0][0], groups[1][0])
    if is_flush:
        return (5, *ranks)
    if is_straight:
        return (4, straight_high)
    if groups[0][1] == 3:
        return (3, groups[0][0], groups[1][0], groups[2][0])
    if groups[0][1] == 2 and groups[1][1] == 2:
        return (2, groups[0][0], groups[1][0], groups[2][0])
    if groups[0][1] == 2:
        return (1, groups[0][0], groups[1][0], groups[2][0], groups[3][0])
    return (0, *ranks)


def eval_7(card_strs: list[str]) -> tuple[int, ...]:
    parsed = [(RANK_VAL[c[0]], c[1]) for c in card_strs]
    best: tuple[int, ...] = (-1,)
    for comb in itertools.combinations(parsed, 5):
        score = eval_5(comb)
        if score > best:
            best = score
    return best


class StdioAgent:
    def __init__(
        self,
        binary: Path,
        args: list[str],
        seed: int,
        rayon_threads: int,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        cmd = [str(binary), "agent-stdio", "--seed", str(seed), *args]
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = str(max(1, rayon_threads))
        if extra_env:
            env.update(extra_env)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )

    def decide(
        self,
        client_pos: int,
        hole_cards: list[str],
        board: list[str],
        action: str,
        hand_id: str,
    ) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = {
            "client_pos": client_pos,
            "hole_cards": hole_cards,
            "board": board,
            "action": action,
            "hand_id": hand_id,
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("agent-stdio terminated unexpectedly")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"agent error on hand={hand_id} action={action!r}: {resp['error']}")
        return resp

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def play_hand(
    sb_agent: StdioAgent,
    bb_agent: StdioAgent,
    sb_hole: list[str],
    bb_hole: list[str],
    full_board: list[str],
    hand_id: str,
    hero_pos: int,
    pair_id: int | None = None,
) -> dict[str, Any]:
    """Play one 200BB HUNL hand (`pos=1` SB/BTN, `pos=0` BB). Returns Slumbot-compatible log record from Hero's perspective."""
    stacks = [19900, 19950]  # [BB, SB]
    street_commit = [100, 50]  # [BB, SB]
    total_commit = [100, 50]
    pot = 150
    street = 0  # 0=preflop, 1=flop, 2=turn, 3=river
    to_act = 1  # SB acts first preflop
    actions_this_street = 0
    action_str = ""
    hero_decisions: list[dict[str, Any]] = []
    villain_decisions: list[dict[str, Any]] = []
    board_lens = [0, 3, 4, 5]
    terminal_street_name = "preflop"

    while True:
        cur_board = full_board[: board_lens[street]]
        actor = to_act
        agent = sb_agent if actor == 1 else bb_agent
        hole = sb_hole if actor == 1 else bb_hole
        resp = agent.decide(actor, hole, cur_board, action_str, hand_id)
        incr: str = resp["incr"]
        dec_rec = {
            "action_before": action_str,
            "board": list(cur_board),
            "incr": incr,
            "street": resp.get("street", ["preflop", "flop", "turn", "river"][street]),
            "ms": float(resp.get("elapsed_ms", 0.0)),
            "iters": int(resp.get("iterations", 0)),
        }
        if "range_policy" in resp and resp["range_policy"] is not None:
            dec_rec["range_policy"] = resp["range_policy"]
        if actor == hero_pos:
            hero_decisions.append(dec_rec)
        else:
            villain_decisions.append(dec_rec)

        action_str += incr
        actions_this_street += 1
        opp = 1 - actor

        if incr == "f":
            terminal_street_name = ["preflop", "flop", "turn", "river"][street]
            winner = opp
            # Net chips for [BB, SB]
            net = [-total_commit[0], -total_commit[1]]
            net[winner] += pot
            hero_win = float(net[hero_pos])
            return {
                "hand": hand_id,
                "pair_id": pair_id,
                "client_pos": hero_pos,
                "hole_cards": list(sb_hole if hero_pos == 1 else bb_hole),
                "bot_hole_cards": list(bb_hole if hero_pos == 1 else sb_hole),
                "board": list(cur_board),
                "action": action_str,
                "terminal_street": terminal_street_name,
                "winnings": hero_win,
                "decisions": hero_decisions,
                "opp_decisions": villain_decisions,
                "villain_decisions": villain_decisions,
            }

        street_closed = False
        if incr == "k":
            if street == 0:
                # Preflop check is always BB option closing preflop
                street_closed = True
            else:
                if actions_this_street >= 2:
                    street_closed = True
        elif incr == "c":
            to_call = max(0, street_commit[opp] - street_commit[actor])
            pay = min(to_call, stacks[actor])
            stacks[actor] -= pay
            street_commit[actor] += pay
            total_commit[actor] += pay
            pot += pay
            if street == 0 and actions_this_street == 1 and actor == 1:
                # SB limp -> BB gets option!
                street_closed = False
            else:
                street_closed = True
        elif incr.startswith("b"):
            target = int(incr[1:])
            max_to = street_commit[actor] + stacks[actor]
            target = min(max(target, street_commit[actor]), max_to)
            pay = target - street_commit[actor]
            stacks[actor] -= pay
            street_commit[actor] = target
            total_commit[actor] += pay
            pot += pay
            street_closed = False
        else:
            raise RuntimeError(f"unsupported action incr {incr!r} on hand={hand_id}")

        if not street_closed:
            to_act = opp
            continue

        # Street closed without fold!
        if stacks[0] == 0 or stacks[1] == 0 or street == 3:
            # Showdown (or all-in runout to river)!
            s_sb = eval_7(sb_hole + full_board)
            s_bb = eval_7(bb_hole + full_board)
            if s_sb > s_bb:
                net = [-total_commit[0], pot - total_commit[1]]
            elif s_bb > s_sb:
                net = [pot - total_commit[0], -total_commit[1]]
            else:
                half = pot / 2.0
                net = [half - total_commit[0], half - total_commit[1]]
            return {
                "hand": hand_id,
                "pair_id": pair_id,
                "client_pos": hero_pos,
                "hole_cards": list(sb_hole if hero_pos == 1 else bb_hole),
                "bot_hole_cards": list(bb_hole if hero_pos == 1 else sb_hole),
                "board": list(full_board),
                "action": action_str,
                "terminal_street": "river",
                "winnings": float(net[hero_pos]),
                "decisions": hero_decisions,
                "opp_decisions": villain_decisions,
                "villain_decisions": villain_decisions,
            }

        street += 1
        street_commit = [0, 0]
        actions_this_street = 0
        to_act = 0  # BB acts first postflop
        action_str += "/"


def paired_bb100_ci95(pair_bb_per_hand: list[float]) -> tuple[float, float]:
    n = len(pair_bb_per_hand)
    if n == 0:
        return 0.0, 0.0
    mean = sum(pair_bb_per_hand) / n
    if n == 1:
        return mean * 100.0, 0.0
    var = sum((x - mean) ** 2 for x in pair_bb_per_hand) / (n - 1)
    se = math.sqrt(var / n)
    return mean * 100.0, 1.96 * se * 100.0


def main() -> int:
    # Quick evaluator self-test
    assert eval_7(["As", "Ah", "Kc", "Qd", "7s", "3c", "2h"]) > eval_7(["Ks", "Kh", "Jc", "Td", "7s", "3c", "2h"])
    assert eval_7(["As", "2s", "3d", "4c", "5h", "Kc", "Qd"])[0] == 4  # wheel straight
    assert eval_7(["As", "Ks", "Qs", "Js", "Ts", "2c", "3d"])[0] == 8  # royal flush
    assert eval_7(["As", "Ah", "2c", "3d", "7s", "9c", "Jh"]) > eval_7(["Ks", "Kh", "2c", "3d", "7s", "9c", "Jh"])

    ap = argparse.ArgumentParser(description="Process-isolated Duplicate 200BB HUNL H2H Arena")
    ap.add_argument("--pairs", type=int, default=200, help="Number of duplicate pairs (2*pairs total hands)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel H2H worker pairs")
    ap.add_argument("--rayon-threads", type=int, default=4, help="RAYON_NUM_THREADS per agent subprocess")
    ap.add_argument("--seed", type=int, default=20260401, help="Base deterministic deal & agent seed")
    ap.add_argument("--log-interval", type=int, default=20, help="Progress print interval in pairs")
    ap.add_argument("--hero-bin", type=Path, required=True, help="Hero pokedr-cli binary")
    ap.add_argument("--hero-args", type=str, required=True, help="Hero agent-stdio flags (quoted string)")
    ap.add_argument("--hero-env", type=str, default="", help="Optional comma-separated KEY=VAL env overrides for Hero")
    ap.add_argument("--villain-bin", type=Path, required=True, help="Villain pokedr-cli binary")
    ap.add_argument("--villain-args", type=str, required=True, help="Villain agent-stdio flags (quoted string)")
    ap.add_argument("--villain-env", type=str, default="", help="Optional comma-separated KEY=VAL env overrides for Villain")
    ap.add_argument("--hand-log", type=Path, default=None, help="Optional Slumbot-compatible JSONL log (Hero POV)")
    args = ap.parse_args()

    def parse_env(spec: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for item in spec.split(","):
            item = item.strip()
            if "=" in item:
                k, v = item.split("=", 1)
                out[k.strip()] = v.strip()
        return out

    hero_env = parse_env(args.hero_env)
    villain_env = parse_env(args.villain_env)
    hero_flags = shlex.split(args.hero_args)
    villain_flags = shlex.split(args.villain_args)

    # Pre-deal deterministic duplicate pairs so results are 100% independent of --workers scheduling!
    deal_rng = random.Random(args.seed)
    deals: list[tuple[int, list[str], list[str], list[str]]] = []
    for p in range(args.pairs):
        cards = deal_rng.sample(DECK, 9)
        deals.append((p, cards[0:2], cards[2:4], cards[4:9]))

    workers = max(1, min(args.workers, args.pairs))
    shards: list[list[tuple[int, list[str], list[str], list[str]]]] = [[] for _ in range(workers)]
    for idx, d in enumerate(deals):
        shards[idx % workers].append(d)

    log_fp = None
    if args.hand_log is not None:
        args.hand_log.parent.mkdir(parents=True, exist_ok=True)
        log_fp = args.hand_log.open("w", encoding="utf-8")

    lock = threading.Lock()
    pair_bb_per_hand: list[float] = []
    all_records: list[dict[str, Any]] = []
    started = time.monotonic()

    def run_worker(wid: int, shard: list[tuple[int, list[str], list[str], list[str]]]) -> None:
        hero = StdioAgent(
            args.hero_bin, hero_flags, args.seed + wid * 10_007, args.rayon_threads, hero_env
        )
        villain = StdioAgent(
            args.villain_bin,
            villain_flags,
            args.seed + 900_001 + wid * 10_007,
            args.rayon_threads,
            villain_env,
        )
        try:
            for p_idx, h1, h2, board in shard:
                # Hand A: Hero=SB (h1), Villain=BB (h2)
                rec_a = play_hand(hero, villain, h1, h2, board, f"p{p_idx}a", hero_pos=1, pair_id=p_idx)
                # Hand B: Villain=SB (h1), Hero=BB (h2)
                rec_b = play_hand(villain, hero, h1, h2, board, f"p{p_idx}b", hero_pos=0, pair_id=p_idx)
                pair_avg_bb = ((rec_a["winnings"] + rec_b["winnings"]) / 2.0) / 100.0
                with lock:
                    pair_bb_per_hand.append(pair_avg_bb)
                    all_records.append(rec_a)
                    all_records.append(rec_b)
                    if log_fp is not None:
                        log_fp.write(json.dumps(rec_a) + "\n")
                        log_fp.write(json.dumps(rec_b) + "\n")
                        log_fp.flush()
                    done = len(pair_bb_per_hand)
                    if args.log_interval > 0 and (done % args.log_interval == 0 or done == args.pairs):
                        bb100, ci95 = paired_bb100_ci95(pair_bb_per_hand)
                        elapsed = time.monotonic() - started
                        print(
                            f"pairs={done:4d}/{args.pairs} hands={done*2:4d} "
                            f"Hero={bb100:+7.2f}±{ci95:6.2f} BB/100 "
                            f"rate={done*2/max(elapsed,1e-3):.2f} h/s elapsed={elapsed:.1f}s",
                            flush=True,
                        )
        finally:
            hero.close()
            villain.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_worker, w, shards[w]) for w in range(workers)]
        for f in futs:
            f.result()

    if log_fp is not None:
        log_fp.close()

    bb100, ci95 = paired_bb100_ci95(pair_bb_per_hand)
    tot_chips = sum(r["winnings"] for r in all_records)
    elapsed = time.monotonic() - started
    print(f"\n=== Duplicate Stdio H2H Summary (pairs={args.pairs}, hands={len(all_records)}, elapsed={elapsed:.1f}s) ===")
    print(f"  Hero vs Villain: {bb100:+.2f} ± {ci95:.2f} BB/100 ({bb100*10.0:+.1f} mBB/hand) | chips={tot_chips:+.0f}")
    for label, pos in [("Hero SB (pos=1)", 1), ("Hero BB (pos=0)", 0)]:
        sub = [r["winnings"] / 100.0 for r in all_records if r["client_pos"] == pos]
        b, c = paired_bb100_ci95(sub)
        print(f"  {label:18s}: n={len(sub):4d} chips={sum(sub)*100:+8.0f} bb/100={b:+7.2f}±{c:6.2f}")
    for st in ["preflop", "flop", "turn", "river"]:
        sub = [r["winnings"] / 100.0 for r in all_records if r["terminal_street"] == st]
        b, c = paired_bb100_ci95(sub)
        print(f"  End={st:8s}: n={len(sub):4d} ({100.0*len(sub)/max(len(all_records),1):4.1f}%) chips={sum(sub)*100:+8.0f} bb/100={b:+7.2f}±{c:6.2f}")
    for who, key in [("Hero", "decisions"), ("Villain", "villain_decisions")]:
        by_st: dict[str, list[float]] = {}
        for r in all_records:
            for d in r[key]:
                by_st.setdefault(d["street"], []).append(d["ms"])
        print(f"  {who} decision latency (ms):")
        for st in ["preflop", "flop", "turn", "river"]:
            vals = sorted(by_st.get(st, []))
            if vals:
                p50 = vals[len(vals) // 2]
                p95 = vals[min(len(vals) - 1, int(len(vals) * 0.95))]
                p99 = vals[min(len(vals) - 1, int(len(vals) * 0.99))]
                print(f"    {st:8s}: n={len(vals):5d} avg={sum(vals)/len(vals):6.1f} p50={p50:6.1f} p95={p95:6.1f} p99={p99:6.1f} max={vals[-1]:6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
