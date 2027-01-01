#!/usr/bin/env python3
"""Evaluate pokedr-agent against the public Slumbot HUNL 200BB HTTP API.

Supports multi-worker concurrent sessions (--workers), live BB/100 +/- 95% CI,
mBB/hand, per-street latency stats, and a leak breakdown by position and
terminal street.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SLUMBOT_BASE = "https://slumbot.com"


def post_json(url: str, payload: dict[str, Any], timeout: float = 30.0, retries: int = 12) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "pokedr-gto-eval/0.2",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(min(2.0 ** attempt * 0.5, 30.0))
    raise RuntimeError(f"Slumbot request failed after {retries} retries ({url}): {last_err}")


def stats_bb100_ci95(winnings_chips: list[float]) -> tuple[float, float]:
    n = len(winnings_chips)
    if n == 0:
        return 0.0, 0.0
    bb_vals = [w / 100.0 for w in winnings_chips]
    mean = sum(bb_vals) / n
    if n == 1:
        return mean * 100.0, 0.0
    var = sum((x - mean) ** 2 for x in bb_vals) / (n - 1)
    se = math.sqrt(var / n)
    return mean * 100.0, 1.96 * se * 100.0


def terminal_street(action: str, board: list[str]) -> str:
    n = len(board)
    if n == 0:
        return "preflop"
    if n == 3:
        return "flop"
    if n == 4:
        return "turn"
    if n == 5:
        return "river"
    slashes = action.count("/")
    return ["preflop", "flop", "turn", "river"][min(slashes, 3)]


class AgentClient:
    def __init__(
        self,
        binary: Path,
        mode: str,
        seed: int,
        extra_args: list[str] | None = None,
        rayon_threads: int | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        cmd = [str(binary), "agent-stdio", "--mode", mode, "--seed", str(seed)]
        if extra_args:
            cmd.extend(extra_args)
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        if rayon_threads is not None and "RAYON_NUM_THREADS" not in env:
            env["RAYON_NUM_THREADS"] = str(max(1, rayon_threads))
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
            raise RuntimeError("pokedr-cli agent-stdio terminated unexpectedly")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"agent error on action={action!r} board={board!r}: {resp['error']}")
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


def print_leak_report(records: list[dict[str, Any]]) -> None:
    print("\n=== Slumbot Diagnostic & Leak Breakdown ===")
    bb100, ci95 = stats_bb100_ci95([r["winnings"] for r in records])
    print(
        f"Overall: hands={len(records)} chips={sum(r['winnings'] for r in records):+.0f} "
        f"bb/100={bb100:+.2f}±{ci95:.2f} mBB/hand={bb100 * 10.0:+.1f}"
    )

    for label, pos in [("SB (Button/IP, pos=1)", 1), ("BB (OOP, pos=0)", 0)]:
        sub = [r["winnings"] for r in records if r["client_pos"] == pos]
        b, c = stats_bb100_ci95(sub)
        print(f"  {label:24s}: hands={len(sub):4d} chips={sum(sub):+8.0f} bb/100={b:+7.2f}±{c:6.2f}")

    print("By terminal street:")
    for st in ["preflop", "flop", "turn", "river"]:
        sub = [r["winnings"] for r in records if r["terminal_street"] == st]
        b, c = stats_bb100_ci95(sub)
        pct = 100.0 * len(sub) / max(len(records), 1)
        print(
            f"  {st:8s}: hands={len(sub):4d} ({pct:4.1f}%) "
            f"chips={sum(sub):+8.0f} bb/100={b:+7.2f}±{c:6.2f}"
        )

    by_dec_st: dict[str, list[float]] = {}
    for r in records:
        for d in r["decisions"]:
            by_dec_st.setdefault(d["street"], []).append(d["ms"])
    print("Decision latency (ms):")
    for st in ["preflop", "flop", "turn", "river"]:
        vals = by_dec_st.get(st, [])
        if vals:
            vals_sorted = sorted(vals)
            p95 = vals_sorted[min(len(vals_sorted) - 1, int(len(vals_sorted) * 0.95))]
            print(
                f"  {st:8s}: n={len(vals):5d} avg={sum(vals)/len(vals):6.2f} "
                f"p95={p95:6.2f} max={max(vals):6.2f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate pokedr-agent against Slumbot API")
    parser.add_argument("--hands", type=int, default=100, help="Total number of hands to play")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent Slumbot sessions (recommended 1-4)")
    parser.add_argument("--mode", choices=["fast", "match"], default="fast", help="Agent profile")
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic RNG seed")
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "target" / "release" / "pokedr-cli",
        help="Path to pokedr-cli binary",
    )
    parser.add_argument("--log-interval", type=int, default=25, help="Print progress every N hands")
    parser.add_argument("--hand-log", type=Path, default=None, help="Optional JSONL hand log output path")
    parser.add_argument("--preflop-bp", type=str, default=None, help="Optional PreflopBlueprint (.pdrpf) path or 'auto'")
    parser.add_argument("--preflop-vnet", type=Path, default=None, help="Optional PreflopFlopAvgNet (.pdrpfvn) for Real-Time Safe Nested Preflop Solving")
    parser.add_argument("--turn-vnet", type=Path, default=None, help="Optional Turn ValueNet (.pdrvn)")
    parser.add_argument("--flop-vnet", type=Path, default=None, help="Optional Flop ValueNet (.pdrvn)")
    parser.add_argument("--safe-turn-vnet", type=Path, default=None, help="Optional Turn-Root Safe Re-Solving ValueNet (.pdrvn, tag=4)")
    parser.add_argument("--safe-river-vnet", type=Path, default=None, help="Optional River-Root Safe Re-Solving ValueNet (.pdrvn, tag=5)")
    parser.add_argument("--flop-game-plan", action="store_true", help="Enable strictly frequency-free Asymmetric Minimax Flop Game-Plan optimization")
    parser.add_argument("--turn-game-plan", action="store_true", help="Enable Mode B/C Turn Game-Plan continuous sizing & Micro-Turn-Lead optimization")
    parser.add_argument("--flop-sizing-prior", type=Path, default=None, help="Optional Flop Plan Critic (.pdrcr2) for Mode C <1ms Flop Game-Plan")
    parser.add_argument("--turn-sizing-prior", type=Path, default=None, help="Optional Turn Plan Critic (.pdrcr2) for Mode C <1ms Turn Game-Plan")
    parser.add_argument("--budget-ms", type=int, default=None, help="Optional Flop/Turn per-street budget override in ms (POKEDR_DIAG_BUDGET_MS)")
    parser.add_argument("--rayon-threads", type=int, default=None, help="Optional explicit RAYON_NUM_THREADS per worker subprocess")
    parser.add_argument("--log-range-policy", action="store_true", help="Export Hero's bit-exact 169/1326 public policy matrix in hand logs for True Range-Marginal Burch-AIVAT")
    args = parser.parse_args()

    if not args.binary.exists():
        print(
            f"error: binary not found at {args.binary}; build with `mbx +stable build --release -p pokedr-cli`",
            file=sys.stderr,
        )
        return 1

    extra_args: list[str] = []
    extra_env: dict[str, str] = {}
    if args.preflop_bp is not None:
        extra_args.extend(["--preflop-bp", str(args.preflop_bp)])
    if args.preflop_vnet is not None:
        extra_args.extend(["--preflop-vnet", str(args.preflop_vnet)])
    if args.turn_vnet is not None:
        extra_args.extend(["--turn-vnet", str(args.turn_vnet)])
    if args.flop_vnet is not None:
        extra_args.extend(["--flop-vnet", str(args.flop_vnet)])
    if args.safe_turn_vnet is not None:
        extra_args.extend(["--safe-turn-vnet", str(args.safe_turn_vnet)])
    if args.safe_river_vnet is not None:
        extra_args.extend(["--safe-river-vnet", str(args.safe_river_vnet)])
    if args.flop_game_plan:
        extra_args.append("--flop-game-plan")
    if args.turn_game_plan:
        extra_args.append("--turn-game-plan")
    if args.log_range_policy:
        extra_args.append("--export-range-policy")
    if args.flop_sizing_prior is not None:
        extra_env["POKEDR_FLOP_SIZING_PRIOR"] = str(args.flop_sizing_prior)
    if args.turn_sizing_prior is not None:
        extra_env["POKEDR_TURN_SIZING_PRIOR"] = str(args.turn_sizing_prior)
    if args.budget_ms is not None and args.budget_ms > 0:
        extra_env["POKEDR_DIAG_BUDGET_MS"] = str(args.budget_ms)

    log_file = None
    if args.hand_log is not None:
        args.hand_log.parent.mkdir(parents=True, exist_ok=True)
        log_file = args.hand_log.open("a", encoding="utf-8")

    workers = max(1, min(args.workers, args.hands))
    base_per_worker = args.hands // workers
    rem = args.hands % workers
    counts = [base_per_worker + (1 if i < rem else 0) for i in range(workers)]

    lock = threading.Lock()
    records: list[dict[str, Any]] = []
    street_counts: dict[str, int] = {"preflop": 0, "flop": 0, "turn": 0, "river": 0}
    total_agent_ms = [0.0]
    total_decisions = [0]
    started = time.monotonic()

    avail_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 0)
    if avail_cpus <= 0:
        try:
            avail_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            avail_cpus = os.cpu_count() or 8
    if args.rayon_threads is not None and args.rayon_threads > 0:
        rayon_per_worker: int | None = args.rayon_threads
    else:
        rayon_per_worker = max(1, avail_cpus // workers) if workers > 1 else avail_cpus

    def run_worker(worker_id: int, n_hands: int) -> None:
        agent = AgentClient(
            args.binary,
            args.mode,
            args.seed + worker_id * 10_007,
            extra_args,
            rayon_threads=rayon_per_worker,
            extra_env=extra_env,
        )
        token: str | None = None
        try:
            for idx in range(1, n_hands + 1):
                payload: dict[str, Any] = {}
                if token:
                    payload["token"] = token
                resp = post_json(f"{SLUMBOT_BASE}/api/new_hand", payload)
                if "error_msg" in resp:
                    # Session expired or reset; start fresh token
                    token = None
                    resp = post_json(f"{SLUMBOT_BASE}/api/new_hand", {})
                    if "error_msg" in resp:
                        raise RuntimeError(f"Slumbot new_hand error: {resp['error_msg']}")
                token = resp.get("token", token)
                hand_id = f"w{worker_id}-h{idx}"
                hand_decisions: list[dict[str, Any]] = []

                while "winnings" not in resp:
                    client_pos = int(resp["client_pos"])
                    hole_cards = list(resp["hole_cards"])
                    board = list(resp.get("board", []))
                    action = str(resp.get("action", ""))

                    t0 = time.monotonic()
                    decision = agent.decide(client_pos, hole_cards, board, action, hand_id)
                    wall_ms = (time.monotonic() - t0) * 1000.0
                    st = decision.get("street", "unknown")
                    incr = decision["incr"]
                    dec_entry: dict[str, Any] = {
                        "action_before": action,
                        "board": board,
                        "incr": incr,
                        "street": st,
                        "ms": round(wall_ms, 2),
                        "iters": decision.get("iterations", 0),
                        "dist": decision.get("distribution"),
                    }
                    if decision.get("range_policy") is not None:
                        dec_entry["range_policy"] = decision["range_policy"]
                    hand_decisions.append(dec_entry)
                    act_resp = post_json(
                        f"{SLUMBOT_BASE}/api/act",
                        {"token": token, "incr": incr},
                    )
                    if "error_msg" in act_resp:
                        raise RuntimeError(
                            f"Slumbot /api/act rejected incr={incr!r} on action={action!r} "
                            f"pos={client_pos} board={board!r}: {act_resp['error_msg']}"
                        )
                    token = act_resp.get("token", token)
                    resp = act_resp

                winnings = float(resp["winnings"])
                final_action = str(resp.get("action", ""))
                final_board = list(resp.get("board", []))
                rec = {
                    "hand": hand_id,
                    "client_pos": int(resp.get("client_pos", -1)),
                    "hole_cards": resp.get("hole_cards"),
                    "bot_hole_cards": resp.get("bot_hole_cards"),
                    "board": final_board,
                    "action": final_action,
                    "terminal_street": terminal_street(final_action, final_board),
                    "winnings": winnings,
                    "decisions": hand_decisions,
                }
                with lock:
                    records.append(rec)
                    for d in hand_decisions:
                        total_agent_ms[0] += d["ms"]
                        total_decisions[0] += 1
                        if d["street"] in street_counts:
                            street_counts[d["street"]] += 1
                    if log_file is not None:
                        log_file.write(json.dumps(rec) + "\n")
                        log_file.flush()
                    done = len(records)
                    if done % args.log_interval == 0 or done == args.hands:
                        bb100, ci95 = stats_bb100_ci95([r["winnings"] for r in records])
                        avg_ms = total_agent_ms[0] / max(total_decisions[0], 1)
                        elapsed = time.monotonic() - started
                        print(
                            f"slumbot hands={done}/{args.hands} mode={args.mode} workers={workers} "
                            f"chips={sum(r['winnings'] for r in records):+.0f} "
                            f"bb_per_100={bb100:+.2f}±{ci95:.2f} mbb_per_hand={bb100 * 10.0:+.1f} "
                            f"avg_agent_ms={avg_ms:.2f} streets={street_counts} elapsed_s={elapsed:.1f}",
                            flush=True,
                        )
        finally:
            agent.close()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(run_worker, wid, n) for wid, n in enumerate(counts) if n > 0]
            for fut in futures:
                fut.result()
    finally:
        if log_file is not None:
            log_file.close()

    print_leak_report(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
