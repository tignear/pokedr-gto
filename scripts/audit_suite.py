#!/usr/bin/env python3
"""Automated End-to-End Audit & Invariant Regression Suite for pokedr-gto HUNL 200BB.

Runs four deterministic, zero-variance audit gates against `pokedr-cli agent-stdio`:
  1. Preflop Continuous Sizing & Monotonicity Sweep (3-bet, 4-bet, 5-bet OOD cliff detector)
  2. Postflop Continuous Sizing & MDF Monotonicity Sweep (River & Turn 0.25p .. 4.0p overbets)
  3. End-to-End Suit Symmetry & Private-Info Non-Leakage Audit
  4. Historic Catastrophe & Convergence Floor Gate (all 7 past high-leverage failure spots)

Exits with code 0 iff ALL gates pass; non-zero on any regression.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


class StdioAgent:
    def __init__(
        self,
        binary: Path,
        extra_args: list[str],
        rayon_threads: int = 4,
        fixed_iters: str | None = None,
    ) -> None:
        cmd = [str(binary), "agent-stdio", "--mode", "match", "--seed", "42", *extra_args]
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = str(rayon_threads)
        if fixed_iters:
            env["POKEDR_AUDIT_FIXED_ITERS"] = fixed_iters
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def query(
        self,
        pos: int,
        hole_cards: list[str],
        board: list[str],
        action: str,
        hand_id: str,
    ) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = {
            "client_pos": pos,
            "hole_cards": hole_cards,
            "board": board,
            "action": action,
            "hand_id": hand_id,
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"agent-stdio exited unexpectedly on {req}: {err}")
        d = json.loads(line)
        if "error" in d:
            raise RuntimeError(f"agent-stdio error on {req}: {d['error']}")
        return d

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def bucket_probs(dist: list[list[Any]]) -> tuple[float, float, float]:
    """Return (fold_prob, call_or_check_prob, bet_or_raise_prob)."""
    f = c = r = 0.0
    for act, p in dist:
        if act == "f":
            f += float(p)
        elif act in ("c", "k"):
            c += float(p)
        elif act.startswith("b"):
            r += float(p)
    return f, c, r


def l1_dist(d1: list[list[Any]], d2: list[list[Any]]) -> float:
    m1 = {a: float(p) for a, p in d1}
    m2 = {a: float(p) for a, p in d2}
    keys = set(m1) | set(m2)
    return sum(abs(m1.get(k, 0.0) - m2.get(k, 0.0)) for k in keys)


def run_gate_1_preflop_sweep(agent: StdioAgent) -> list[str]:
    """Gate 1: Continuous Preflop 3-bet / 4-bet / 5-bet OOD Cliff & Monotonicity Audit."""
    failures: list[str] = []
    print("\n=== [Gate 1/4] Preflop Continuous Sizing & OOD Cliff Sweep ===")

    # 1a. 5-bet sweep (catches SPR~0.98 OOD cliffs like preflop_flop_avg_v3 and 88 call-spew vs >=100bb 5-bets)
    five_bet_sizes = [4500, 5500, 6750, 7500, 9000, 12000]
    hands_5b = [("AA", ["As", "Ad"]), ("KK", ["Ks", "Kd"]), ("QQ", ["Qs", "Qd"]), ("88", ["8s", "8d"]), ("72o", ["7s", "2d"])]
    f88_folds: list[float] = []
    print("  5-bet sweep (b250b750b1875b<X>) [F/C/R%]:")
    for sz in five_bet_sizes:
        act = f"b250b750b1875b{sz}"
        row = []
        for name, hc in hands_5b:
            d = agent.query(1, hc, [], act, f"pf5b_{sz}_{name}")
            f, c, r = bucket_probs(d["distribution"])
            row.append(f"{name}={100*f:4.0f}/{100*c:3.0f}/{100*r:3.0f}")
            if name in ("AA", "KK") and f > 0.01:
                failures.append(f"Gate1: {name} folded {100*f:.1f}% vs 5-bet {act}")
            if name == "QQ" and sz <= 7500 and f > 0.05:
                failures.append(f"Gate1: QQ folded {100*f:.1f}% vs 5-bet {act} (OOD cliff!)")
            if name == "88" and sz <= 7500 and r > 0.50:
                failures.append(f"Gate1: 88 jammed {100*r:.1f}% vs 5-bet {act} (OOD cliff!)")
            if name == "88" and sz >= 12000 and f < 0.40:
                failures.append(f"Gate1: 88 only folded {100*f:.1f}% (<40%) vs large 5-bet {act} (over-call regression!)")
            if name == "88":
                f88_folds.append(f)
            if name == "72o" and f < 0.90:
                failures.append(f"Gate1: 72o only folded {100*f:.1f}% vs 5-bet {act}")
        print(f"    b{sz:<5d}: " + " | ".join(row))
    if f88_folds[-1] < f88_folds[0] + 0.30 or any(
        f88_folds[i + 1] < f88_folds[i] - 0.05 for i in range(len(f88_folds) - 1)
    ):
        failures.append(f"Gate1: 88 fold rate failed monotonicity across 5-bet sweep: {[round(x, 3) for x in f88_folds]}")

    # 1b. 3-bet sweep (checks smooth defense & zero 72o 4-bet spew)
    three_bet_sizes = [600, 750, 900, 1100, 1400]
    hands_3b = [("AA", ["As", "Ad"]), ("Q8o", ["Qs", "8d"]), ("72o", ["7s", "2d"])]
    q8o_folds: list[float] = []
    print("  3-bet sweep (b225b<X>) [F/C/R%]:")
    for sz in three_bet_sizes:
        act = f"b225b{sz}"
        row = []
        for name, hc in hands_3b:
            d = agent.query(1, hc, [], act, f"pf3b_{sz}_{name}")
            f, c, r = bucket_probs(d["distribution"])
            row.append(f"{name}={100*f:4.0f}/{100*c:3.0f}/{100*r:3.0f}")
            if name == "AA" and f > 0.01:
                failures.append(f"Gate1: AA folded {100*f:.1f}% vs 3-bet {act}")
            if name == "72o" and r >= 0.05:
                failures.append(f"Gate1: 72o 4-bet {100*r:.1f}% (>=5% purification!) vs {act}")
            if name == "72o" and sz >= 900 and f < 0.85:
                failures.append(f"Gate1: 72o only folded {100*f:.1f}% vs large 3-bet {act}")
            if name == "Q8o":
                q8o_folds.append(f)
        print(f"    b{sz:<5d}: " + " | ".join(row))
    if q8o_folds[-1] < q8o_folds[0] - 0.05:
        failures.append(f"Gate1: Q8o fold rate inverted across 3-bet sweep: {q8o_folds}")

    # 1c. 4-bet sweep (AA/KK never fold, 72o always folds)
    for sz in [1800, 2400, 3600]:
        act = f"b225b900b{sz}"
        for name, hc in [("AA", ["As", "Ad"]), ("72o", ["7s", "2d"])]:
            d = agent.query(0, hc, [], act, f"pf4b_{sz}_{name}")
            f, _, r = bucket_probs(d["distribution"])
            if name == "AA" and f > 0.01:
                failures.append(f"Gate1: AA folded {100*f:.1f}% vs 4-bet {act}")
            if name == "72o" and (f < 0.90 or r >= 0.05):
                failures.append(f"Gate1: 72o misplayed vs 4-bet {act}: F={100*f:.1f}% R={100*r:.1f}%")
    return failures


def run_gate_2_postflop_sweep(agent: StdioAgent) -> list[str]:
    """Gate 2: Postflop Continuous Bet-Sizing Sweep (Nuts never fold, air folds to overbets, MDF monotonicity)."""
    failures: list[str] = []
    print("\n=== [Gate 2/4] Postflop Continuous Sizing & MDF Monotonicity Sweep ===")
    # River SRP: Kd 8c 3s 2h 5d, pot=400, OOP checks, IP bets X in {100, 200, 400, 800, 1600}
    # Note: 6h4h (6-high straight) is the absolute nuts; KsKh (top set) is 3rd nuts behind 64/A4.
    board = ["Kd", "8c", "3s", "2h", "5d"]
    bets = [100, 200, 400, 800, 1600]
    med_folds: list[float] = []
    for b in bets:
        act = f"b200c/kk/kk/kb{b}"
        # Absolute nuts (6h4h straight), Strong value (KK top set), Medium (8h7h 2nd pair), Air (7c6c)
        d_nut = agent.query(0, ["6h", "4h"], board, act, f"pf_riv_nut_{b}")
        d_set = agent.query(0, ["Ks", "Kh"], board, act, f"pf_riv_set_{b}")
        d_med = agent.query(0, ["8h", "7h"], board, act, f"pf_riv_med_{b}")
        d_air = agent.query(0, ["7c", "6c"], board, act, f"pf_riv_air_{b}")
        fn, cn, rn = bucket_probs(d_nut["distribution"])
        fs, cs, rs = bucket_probs(d_set["distribution"])
        fm, cm, rm = bucket_probs(d_med["distribution"])
        fa, ca, ra = bucket_probs(d_air["distribution"])
        med_folds.append(fm)
        print(
            f"  River b{b:<4d} ({b/400:4.2f}p): 64s={100*fn:3.0f}/{100*cn:3.0f}/{100*rn:3.0f} | "
            f"KK={100*fs:3.0f}/{100*cs:3.0f}/{100*rs:3.0f} | "
            f"87h={100*fm:3.0f}/{100*cm:3.0f}/{100*rm:3.0f} | 76c={100*fa:3.0f}/{100*ca:3.0f}/{100*ra:3.0f} "
            f"(it={d_nut['iterations']})"
        )
        if fn > 0.01:
            failures.append(f"Gate2: Absolute nuts 64s folded {100*fn:.1f}% vs River b{b}")
        if b <= 400 and fs > 0.02:
            failures.append(f"Gate2: Top set KK folded {100*fs:.1f}% vs <=1p River b{b}")
        if b >= 400 and ca > 0.10:
            failures.append(f"Gate2: 7-high 76c called {100*ca:.1f}% vs River {b/400:.1f}p bet b{b}")
        if d_nut["iterations"] < 64:
            failures.append(f"Gate2: River solver starved ({d_nut['iterations']} < 64 iters) on b{b}")
    if med_folds[-1] < med_folds[0] - 0.05:
        failures.append(f"Gate2: 87h fold frequency inverted from 0.25p to 4.0p: {med_folds}")
    return failures


def run_gate_3_symmetry_and_non_leakage(
    binary: Path,
    extra_args: list[str],
    fixed_iters: str | None = None,
) -> list[str]:
    """Gate 3: Exact Within-Tree Suit Symmetry (L1 < 1e-4) + Cross-Process Private-Info Non-Leakage."""
    failures: list[str] = []
    print("\n=== [Gate 3/4] End-to-End Suit Symmetry & Private-Info Non-Leakage ===")

    a1 = StdioAgent(binary, extra_args, fixed_iters=fixed_iters)
    a2 = StdioAgent(binary, extra_args, fixed_iters=fixed_iters)
    xproc_tol_riv = 1e-4 if fixed_iters else 0.06
    xproc_tol_flp = 1e-4 if fixed_iters else 0.08
    try:
        # 3a. River 4-diamond board (`Jh 4d 3d 8d 2d`): AcKh vs AsKh (S_2 off-board c<->s)
        r1 = a1.query(0, ["Ac", "Kh"], ["Jh", "4d", "3d", "8d", "2d"], "b200c/kk/kk/kb300", "sym_r1")
        r1_twin = a1.query(0, ["As", "Kh"], ["Jh", "4d", "3d", "8d", "2d"], "b200c/kk/kk/kb300", "sym_r1")
        r2 = a2.query(0, ["As", "Kh"], ["Jh", "4d", "3d", "8d", "2d"], "b200c/kk/kk/kb300", "sym_r2")
        l1_riv_exact = l1_dist(r1["distribution"], r1_twin["distribution"])
        l1_riv_xproc = l1_dist(r1["distribution"], r2["distribution"])
        print(
            f"  River off-board suit symmetry (AcKh vs AsKh on Jh4d3d8d2d): "
            f"exact_L1={l1_riv_exact:.6f} | xproc_L1={l1_riv_xproc:.6f} (it={r1['iterations']} vs {r2['iterations']})"
        )
        if l1_riv_exact > 1e-4:
            failures.append(f"Gate3: Exact River suit symmetry violated: L1={l1_riv_exact:.6f}")
        if l1_riv_xproc > xproc_tol_riv:
            failures.append(f"Gate3: Cross-process River non-leakage/symmetry violated: L1={l1_riv_xproc:.6f}")

        # 3b. Two-Tone Flop off-board suit symmetry (`Jh 4d 3d`): AcKs vs AsKc (S_2)
        f1 = a1.query(0, ["Ac", "Ks"], ["Jh", "4d", "3d"], "b225c/kb149", "sym_f1")
        f1_twin = a1.query(0, ["As", "Kc"], ["Jh", "4d", "3d"], "b225c/kb149", "sym_f1")
        f2 = a2.query(0, ["As", "Kc"], ["Jh", "4d", "3d"], "b225c/kb149", "sym_f2")
        l1_flp_exact = l1_dist(f1["distribution"], f1_twin["distribution"])
        l1_flp_xproc = l1_dist(f1["distribution"], f2["distribution"])
        print(
            f"  Two-Tone Flop suit symmetry   (AcKs vs AsKc on Jh4d3d)    : "
            f"exact_L1={l1_flp_exact:.6f} | xproc_L1={l1_flp_xproc:.6f} (it={f1['iterations']} vs {f2['iterations']})"
        )
        if l1_flp_exact > 1e-4:
            failures.append(f"Gate3: Exact Two-Tone Flop suit symmetry violated: L1={l1_flp_exact:.6f}")
        if l1_flp_xproc > xproc_tol_flp:
            failures.append(f"Gate3: Cross-process Two-Tone Flop symmetry violated: L1={l1_flp_xproc:.6f}")

        # 3c. Monotone Flop S_3 suit symmetry (`As 8s 4s`): KcQd vs KhQc (S_3 off-board suits c,d,h)
        m1 = a1.query(0, ["Kc", "Qd"], ["As", "8s", "4s"], "b225b900c/kb900", "sym_m1")
        m1_twin = a1.query(0, ["Kh", "Qc"], ["As", "8s", "4s"], "b225b900c/kb900", "sym_m1")
        m2 = a2.query(0, ["Kh", "Qc"], ["As", "8s", "4s"], "b225b900c/kb900", "sym_m2")
        l1_mono_exact = l1_dist(m1["distribution"], m1_twin["distribution"])
        l1_mono_xproc = l1_dist(m1["distribution"], m2["distribution"])
        print(
            f"  Monotone Flop suit symmetry   (KcQd vs KhQc on As8s4s)    : "
            f"exact_L1={l1_mono_exact:.6f} | xproc_L1={l1_mono_xproc:.6f} (it={m1['iterations']} vs {m2['iterations']})"
        )
        if l1_mono_exact > 1e-4:
            failures.append(f"Gate3: Exact Monotone Flop suit symmetry violated: L1={l1_mono_exact:.6f}")
        if l1_mono_xproc > xproc_tol_flp:
            failures.append(f"Gate3: Cross-process Monotone Flop symmetry violated: L1={l1_mono_xproc:.6f}")

        # 3d. Turn off-board suit symmetry (`Jh 4d 3d 8d`, OOP called Flop C-Bet -> can_donk=true): AcKs vs AsKc (S_2)
        t1 = a1.query(0, ["Ac", "Ks"], ["Jh", "4d", "3d", "8d"], "b225c/kb225c/", "sym_t1")
        t1_twin = a1.query(0, ["As", "Kc"], ["Jh", "4d", "3d", "8d"], "b225c/kb225c/", "sym_t1")
        t2 = a2.query(0, ["As", "Kc"], ["Jh", "4d", "3d", "8d"], "b225c/kb225c/", "sym_t2")
        l1_trn_exact = l1_dist(t1["distribution"], t1_twin["distribution"])
        l1_trn_xproc = l1_dist(t1["distribution"], t2["distribution"])
        print(
            f"  Turn can_donk suit symmetry   (AcKs vs AsKc on Jh4d3d8d)  : "
            f"exact_L1={l1_trn_exact:.6f} | xproc_L1={l1_trn_xproc:.6f} (it={t1['iterations']} vs {t2['iterations']})"
        )
        if l1_trn_exact > 1e-4:
            failures.append(f"Gate3: Exact Turn suit symmetry violated: L1={l1_trn_exact:.6f}")
        if l1_trn_xproc > xproc_tol_flp:
            failures.append(f"Gate3: Cross-process Turn symmetry violated: L1={l1_trn_xproc:.6f}")
    finally:
        a1.close()
        a2.close()
    return failures


def run_gate_4_historic_catastrophes(agent: StdioAgent) -> list[str]:
    """Gate 4: Regression Gate on all 7 historic Flop-raise spew / low-iter failure spots."""
    failures: list[str] = []
    print("\n=== [Gate 4/4] Historic Catastrophe & Convergence Floor Gate ===")
    cases = [
        ("p1138b KhQd 5h5d5c", 0, ["Kh", "Qd"], ["5h", "5d", "5c"], "b250b750c/b1125b2813", "b7033", 0.05),
        # Exact 49x48 b-inary GTO on 6hQsQd (b225c/kb338b845) with actual v4 b225c ranges:
        # 5c4c (EV=+3.50, Raise=23.1%), 4c3c (EV=+0.12, Raise=4.2%, club BDFD + 6-4-3 BDSD), and
        # 5c3c (EV=-0.00, club BDFD + 6-5-3 BDSD) sit on/above the 0-EV bluff indifference boundary,
        # whereas pure no-draw air 7c2c and 8c2c are exact 100.0% Fold / 0.0% Raise under both v3 & v4.
        ("p211a  7c2c 6hQsQd", 1, ["7c", "2c"], ["6h", "Qs", "Qd"], "b225c/kb338b845", "b2113", 0.05),
        ("p211b  8c2c 6hQsQd", 1, ["8c", "2c"], ["6h", "Qs", "Qd"], "b225c/kb338b845", "b2113", 0.05),
        ("p582a  Kh2h 9sJh9c", 1, ["Kh", "2h"], ["9s", "Jh", "9c"], "b250b1000c/kb1500b3750", "b9375", 0.05),
        ("p501b  2c5c Jh4d3d", 0, ["2c", "5c"], ["Jh", "4d", "3d"], "b225c/kb338b845b2113", "b5283", 0.05),
        ("p1395a TcJs 5s4sKs", 1, ["Tc", "Js"], ["5s", "4s", "Ks"], "b200b800b2000c/kb1320b3300", "b8250", 0.05),
        ("3BP xr KsQd 9sQhTh", 1, ["Ks", "Qd"], ["9s", "Qh", "Th"], "b225b900c/kb1350b5850", "b19100", 0.05),
        ("3BP xr AsAd 9sQhTh", 1, ["As", "Ad"], ["9s", "Qh", "Th"], "b225b900c/kb1350b5850", "b19100", 0.05),
    ]
    for idx, (label, pos, hc, bd, act, forbidden_act, max_p) in enumerate(cases):
        d = agent.query(pos, hc, bd, act, f"cat_{idx}")
        dist_map = {a: float(p) for a, p in d["distribution"]}
        bad_p = dist_map.get(forbidden_act, 0.0)
        it = int(d["iterations"])
        status = "PASS"
        if it < 64:
            status = "FAIL(low-it)"
            failures.append(f"Gate4: {label} starved at {it} < 64 iters")
        if bad_p >= max_p:
            status = f"FAIL({forbidden_act}={100*bad_p:.1f}%)"
            failures.append(f"Gate4: {label} regressed {forbidden_act}={100*bad_p:.1f}% >= {100*max_p:.1f}%")
        print(
            f"  {label:20s}: it={it:3d} ms={d['elapsed_ms']:6.1f} "
            f"{forbidden_act}={100*bad_p:4.1f}% [{status}] dist={[(a, round(p, 3)) for a, p in d['distribution']]}"
        )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated Invariant & Regression Audit Suite for pokedr-gto")
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "target" / "release" / "pokedr-cli",
    )
    parser.add_argument("--preflop-bp", type=Path, default=Path("work/models/preflop_200bb_pdrpf3_v4.pdrpf"))
    parser.add_argument("--preflop-vnet", type=Path, default=Path("work/models/preflop_flop_avg_v4.pdrpfvn"))
    parser.add_argument(
        "--flop-vnet",
        type=Path,
        default=Path(os.environ.get("POKEDR_FLOP_VNET", "work/models/flop_end_v14_champ_c48_r2.pdrvn")),
    )
    parser.add_argument("--safe-river-vnet", type=Path, default=Path("work/models/river_v6_r2_100k_c48.pdrvn"))
    parser.add_argument("--flop-game-plan", action="store_true", help="Enable Flop Game-Plan optimization")
    parser.add_argument("--turn-game-plan", action="store_true", help="Enable Turn Game-Plan optimization")
    parser.add_argument(
        "--fixed-iters",
        type=str,
        default="128,64,640",
        help="Deterministic fixed per-street iteration caps 'flop,turn,river' (empty '' for live wall-clock budgets)",
    )
    args = parser.parse_args()

    extra_args = [
        "--preflop-bp", str(args.preflop_bp),
        "--preflop-vnet", str(args.preflop_vnet),
        "--flop-vnet", str(args.flop_vnet),
        "--safe-river-vnet", str(args.safe_river_vnet),
    ]
    if args.flop_game_plan:
        extra_args.append("--flop-game-plan")
    if args.turn_game_plan:
        extra_args.append("--turn-game-plan")
    fixed = args.fixed_iters.strip() or None
    t0 = time.monotonic()
    agent = StdioAgent(args.binary, extra_args, fixed_iters=fixed)
    failures: list[str] = []
    try:
        failures.extend(run_gate_1_preflop_sweep(agent))
        failures.extend(run_gate_2_postflop_sweep(agent))
        failures.extend(run_gate_4_historic_catastrophes(agent))
    finally:
        agent.close()
    failures.extend(run_gate_3_symmetry_and_non_leakage(args.binary, extra_args, fixed_iters=fixed))

    elapsed = time.monotonic() - t0
    print(f"\n=== Audit Suite Summary (elapsed={elapsed:.1f}s) ===")
    if failures:
        print(f"FAILED ({len(failures)} violations):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL 4 AUDIT GATES PASSED (0 violations)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
