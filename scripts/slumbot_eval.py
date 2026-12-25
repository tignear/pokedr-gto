#!/usr/bin/env python3
"""Evaluate pokedr-agent against the public Slumbot HUNL 200BB HTTP API.

Starts `pokedr-cli agent-stdio` as a persistent JSONL subprocess and plays `N`
hands against https://slumbot.com/api/{new_hand,act}, reporting BB/100 +/- 95% CI,
mBB/hand, latency stats, and optional hand logs (outside target/).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SLUMBOT_BASE = "https://slumbot.com"


def post_json(url: str, payload: dict[str, Any], timeout: float = 30.0, retries: int = 5) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "pokedr-gto-eval/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(min(2.0 ** attempt * 0.5, 8.0))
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


class AgentClient:
    def __init__(self, binary: Path, mode: str, seed: int) -> None:
        self.proc = subprocess.Popen(
            [str(binary), "agent-stdio", "--mode", mode, "--seed", str(seed)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate pokedr-agent against Slumbot API")
    parser.add_argument("--hands", type=int, default=50, help="Number of hands to play")
    parser.add_argument("--mode", choices=["fast", "match"], default="fast", help="Agent profile")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "target" / "release" / "pokedr-cli",
        help="Path to pokedr-cli binary",
    )
    parser.add_argument("--log-interval", type=int, default=10, help="Print progress every N hands")
    parser.add_argument("--hand-log", type=Path, default=None, help="Optional JSONL hand log output path")
    parser.add_argument("--token", type=str, default=None, help="Optional existing Slumbot session token")
    args = parser.parse_args()

    if not args.binary.exists():
        print(f"error: binary not found at {args.binary}; build with `mbx +stable build --release -p pokedr-cli`", file=sys.stderr)
        return 1

    log_file = None
    if args.hand_log is not None:
        args.hand_log.parent.mkdir(parents=True, exist_ok=True)
        log_file = args.hand_log.open("a", encoding="utf-8")

    agent = AgentClient(args.binary, args.mode, args.seed)
    token = args.token
    winnings_list: list[float] = []
    street_counts: dict[str, int] = {"preflop": 0, "flop": 0, "turn": 0, "river": 0}
    total_agent_ms = 0.0
    total_decisions = 0
    started = time.monotonic()

    try:
        for hand_num in range(1, args.hands + 1):
            payload: dict[str, Any] = {}
            if token:
                payload["token"] = token
            resp = post_json(f"{SLUMBOT_BASE}/api/new_hand", payload)
            if "error_msg" in resp:
                raise RuntimeError(f"Slumbot new_hand error: {resp['error_msg']}")
            token = resp.get("token", token)
            hand_id = f"slumbot-{hand_num}"
            hand_decisions: list[dict[str, Any]] = []

            while "winnings" not in resp:
                client_pos = int(resp["client_pos"])
                hole_cards = list(resp["hole_cards"])
                board = list(resp.get("board", []))
                action = str(resp.get("action", ""))

                t0 = time.monotonic()
                decision = agent.decide(client_pos, hole_cards, board, action, hand_id)
                wall_ms = (time.monotonic() - t0) * 1000.0
                total_agent_ms += wall_ms
                total_decisions += 1
                st = decision.get("street", "unknown")
                if st in street_counts:
                    street_counts[st] += 1
                incr = decision["incr"]
                hand_decisions.append(
                    {
                        "action_before": action,
                        "board": board,
                        "incr": incr,
                        "street": st,
                        "ms": round(wall_ms, 2),
                        "iters": decision.get("iterations", 0),
                    }
                )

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
            winnings_list.append(winnings)

            if log_file is not None:
                record = {
                    "hand": hand_num,
                    "client_pos": resp.get("client_pos"),
                    "hole_cards": resp.get("hole_cards"),
                    "bot_hole_cards": resp.get("bot_hole_cards"),
                    "board": resp.get("board"),
                    "action": resp.get("action"),
                    "winnings": winnings,
                    "decisions": hand_decisions,
                }
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()

            if hand_num % args.log_interval == 0 or hand_num == args.hands:
                bb100, ci95 = stats_bb100_ci95(winnings_list)
                avg_ms = total_agent_ms / max(total_decisions, 1)
                elapsed = time.monotonic() - started
                print(
                    f"slumbot hands={hand_num}/{args.hands} mode={args.mode} "
                    f"chips={sum(winnings_list):+.0f} bb_per_100={bb100:+.2f}±{ci95:.2f} "
                    f"mbb_per_hand={bb100 * 10.0:+.1f} decisions={total_decisions} "
                    f"avg_agent_ms={avg_ms:.2f} streets={street_counts} elapsed_s={elapsed:.1f}",
                    flush=True,
                )
    finally:
        agent.close()
        if log_file is not None:
            log_file.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
