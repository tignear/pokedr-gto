# System Card: Continuous Bet-Size Optimization for 200BB HUNL & 6-Max MTT (ICM/FGS/PKO)

**Status**: 200BB HUNL Continuous Sizing Verified (`v17_cont` + Split Critics `PDRCR002`/`PDRCR001`); 6-Max MTT Tournament Stack & Evaluation Harnesses Hardened in Code (`p_tie + u_tie`, physical FGS seat order + unified forced-seat/no-impossible-steal FGS settlement, exact blocker-aware 3-way showdown + scale-invariant zero-own-reach push/fold CFR, constant-baseline shift-invariant `N = 2..=9` flat-payout exactness, Poker TDA Rule 49-A/B betting reopening + payout-independent Layer 4B topology + induction-verified `<=3` showdown invariant, separated individual-ante + BBA + external dead-pot settlement + `<1e-12` Martingale VR, common-root Layer 5 + initial-call refund + live-precedence cross-street probe & preflop cache isolation, strict zero-reach/bounds/FGS-verified G6 audit, collinear-safe 2D convex-hull projection & centered flat-curve normalization, 2-raise offline Turn labels, lock-protected streaming atomic `.pdrmanifest.json` + `.pdrgrp` v3 / `PDRTGRP2` cryptographic provenance + immutable `.pdrsob` enrichment + full duplicate-shard rejection, Independent Frozen-Pilot Split Student-$t$ Q-AIVAT — clean `PFVN3 Gen-3`, `V16.1+u_tie`, `Turn/Flop v3.4` Critic retraining and confirmatory repaired-harness runs pending final dual-audit sign-off).
**Scope**: Heads-Up No-Limit Hold'em (`200BB` unraked ChipEV) and Multi-Table Tournament (`2..9-max` preflop + HU postflop under general non-zero-sum 1D utility curves: Malmuth-Harville ICM, FGS-1/2, Extreme Satellites, PKO/Mystery Bounty, and Capped Rake). Multiway (`3-way+`) postflop trees are explicitly out of scope.

---

## 1. System Overview & Architecture

Conventional poker solvers freeze a small static menu of bet sizes (e.g., `33% / 75%` pot on Flop, `50% / 100%` pot on Turn) before running CFR. That static menu systematically misses game-theoretically optimal continuous sizings—such as `12–25%` pot micro-leads on board-changing turns, `25%` range-expanding small C-bets in 3-bet pots, `150%+` overbets on dynamic deep-stack flops, and utility-curve-induced all-in/kink sizings under ICM, PKO bounties, or capped rake.

Our continuous bet-sizing architecture solves this online within sub-second live decision budgets through five interlocking components:

1. **Strict Mode B Pure-Offensive Double-Oracle (`ACM-DO`)**:
   - At the start of Flop or Turn, Hero probes continuous candidate sizes over $[0.18P, 2.50P] \cup \{b_{\text{geo}}, b_{\text{kink}}, \text{AllIn}\}$ (down to $0.12P$ on Turn) via simultaneous 2-leaf ValueNet or exact 44-River probing with an Anti-Goodhart Lower-Confidence-Bound penalty proportional to $(1 + 2b/P)$ (exact `0.0` penalty on `AllIn`, never defensive pruning).
   - **Zero Frequency Pruning**: Candidate plans are ranked strictly by exact bilevel minimax equilibrium value $V_H^*(T_H, T_V^{\text{det}+}) - \kappa_{\text{leaf}} N_{\text{leaves}}$ under fixed deterministic DCFR+ iterations—never by action frequency thresholds.
2. **High-Deterrence Villain Grid & Add-Only Counter-Check ($T_V^{\text{det}+}$)**:
   - Villain's response tree $T_V^{\text{det}}$ is **never** shrunk when optimizing Hero's plan.
   - Whenever Hero's candidate includes a small bet $\le 0.50P$ (hardened from $0.35P$), Villain's large counter-raises (`{1.50P, 2.50P, AllIn}` on Flop; `{1.25P, AllIn}` on Turn) are probed and any profitable deterrent is added monotonically to $T_V^{\text{det}+}$, preventing `0.25p–0.50p -> large XR` LBR collapse.
   - Turn roots default to `max_raises = 2` in Pass 2 (unlocking Turn 3-betting while Pass-1 scouting caps at `1` for latency), and `PDRCR002` ICM-aware Critics auto-enable across all formats (ChipEV, ICM, FGS, Satellite, PKO, and Rake).
3. **Distilled Two-Tower Candidate-Scoring Critic ($Q_\theta(s, T_H)$, `PDRCR002`)**:
   - Online Mode B scouting costs `~105–375ms` per street root, starving Pass 2 CFR iterations under live budgets. We distill Mode B + contrastive reference menus into a Two-Tower Candidate-Scoring Critic scoring every candidate in **`1.1–3.9ms`** (`~97x` faster), returning almost the entire budget to Pass 2 DCFR+.
   - `PDRCR002` encodes a `122`-dim strictly public, suit-canonicalized, pot-scale-invariant, independently affine-invariant state representation (range/equity/joint $4\times 4$ matrix, SPR, geometric size $b_{\text{geo}}$, capped-rake kink $b_{\text{kink}}$, 10-dim board texture + role-ordered flush-draw geometry, and 33-dim unified `HuUtilityCurve` features) paired with `38`-dim candidate plan features (`CRITIC_V2_CAND_DIM = 38`).
   - Trained with EV-temperature listwise KL loss ($\tau = 2.5\text{ mPot}$) + within-spot relative Huber loss (immune to multimodal mean-collapse).
4. **Live Re-Solving & MDF Snap-Replace Integrity (Fixes A1–A5)**:
   - Observed off-grid live bets/raises by either player use exact MDF Snap-Replace (`0.25` log-ratio threshold on raises, matched `min_reach = 0.015` fallback) so forced action histories never inject low-reach ghost twin branches.
   - Exact $S_4$ suit canonicalization guarantees `0.000000` cross-process suit-permutation invariance and zero private-hand leakage (`hero_hand = None` in all planning/feature extractors).
   - Safe Nested Re-Solving protects both Turn roots (via `--safe-turn-vnet` / `POKEDR_SAFE_TURN_VNET`, `safe_resolving_margin = 0.015`) and River subgames (via `TurnRiverBridge`), cutting Match-mode `unconfigured` safe-gadget roots from `59.2%` to **`0.0%`** (`48/48` active, `failed=0`).
5. **Calibrated Gen-2 Continuous ValueNets (`v17_cont`) & Closed-Loop Preflop (`PFv5b`)**:
   - Warm-started from universal ChipEV `V14u` (`PDRVN014`) with balanced full-range replay (`160k+` Flop-End / `43k+` Flop-Root) + `K=96/112` Critic-generated continuous trees + exact 49×48 anchors, passing our `|bias| < 3.0 mPot` EQR Calibration Gate before generating 1,755-Flop-integrated preflop targets (`PFv5b`).

---

## 2. Non-Circular Evaluation Summary (200BB HUNL)

### 2.1 Postflop Continuous Sizing: Unified Exact Full-Tree Benchmarks (Zero ValueNet in Evaluator)

All benchmarks below evaluate every method under **strictly equal wall-clock budgets** against exact full-tree minimax / exploitability oracles (zero neural approximation in the judge):

#### A. Flop Unified 49×48 Rich Continuous Oracle (`7` ChipEV archetypes, equal `650ms` budget, `max_combos=48`)

| Method | Mean Loss (% Pot) | vs `Base1` | Max Worst-Spot Loss | Avg Scout Time | Avg Pass 2 Iters |
|---|---:|---:|---:|---:|---:|
| `Base0` (Static 33%/75%, 2.5x raise) | 34.89% | +33.0% | 49.49% | 0.0 ms | — |
| `Base1` (Static 33%/75%, 0.85P raise) | 26.24% | 0.0% | 37.42% | 0.0 ms | 164.0 |
| `Freq` (Frequency-pruned) | 17.69% | -32.6% | 24.42% | — | — |
| `GP-v1` (Discrete minimax scout) | 16.31% | -37.8% | 18.86% | 232.0 ms | 100.6 |
| `Mode B` (`GP-v2` online ACM-DO) | 18.40% | -29.9% | 27.07% | 374.8 ms | 72.6 |
| Legacy `v3` Critic (`PDRCR001`) | 21.28% | -18.9% | 32.15% | 3.56 ms | 162.9 |
| **`v3.1` Critic (`flop_critic_v31.pdrcr2`)** | **16.21%** | **-38.2%** | **18.14%** | **3.85 ms (`97×`)** | **155.4** |

- **Bubble ICM 3-Spot Flop Subset (`equal 650ms`)**: `Base1 = 17.17%`, `Freq = 14.46%`, `GP-v1 = 14.29%`, `Mode B = 14.07%`, Legacy `v3 = 13.55%`, `v3.1 = 14.66%` (`-14.6%` vs `Base1`, `+4.2%` vs `Mode B`). *Caveat*: Only `N=3` ICM spots were tested here, and ChipEV-focused `v3.1` slightly trails Mode B / old `v3` on ICM—addressed in Section 7 by dedicated 6-regime `PDRCR002-ICM` training.

#### B. Turn Exact 44-River Continuum Benchmark (`16` spots across Multi-Size, Deterrence, ICM, Capped Rake, equal `400ms`)

| Method | 16-Spot Mean Loss (mPot) | vs `BaseTurn` | Micro-Turn-Lead 4-Spot Subset (mPot) | Avg Scout Time |
|---|---:|---:|---:|---:|
| `BaseTurn` (Static 50%/100% + 50% donk) | 513.16 | 0.0% | 422.22 | 0.0 ms |
| `Mode B` (`TurnGP-Ex` online ACM-DO) | 468.76 | -8.7% | 302.21 (-28.4%) | 105.0 ms |
| `turn_critic_v31.pdrcr2` | 471.13 | -7.8% (vs 511.13) | 314.02 (-26.9%) | 1.36 ms |
| **`plan_critic_v3.pdrcr1` (Champion Turn)** | **453.59** | **-11.6%** | **246.75 (-41.6%)** | **1.12 ms (`94×`)** |

*Deployment Choice*: Champion 200BB live agent uses the split-critic pair `flop_critic_v31.pdrcr2` (Flop) + `plan_critic_v3.pdrcr1` (Turn). (See Section 5 for the known `PDRCR001` pot-scale caveat on legacy `plan_critic_v3.pdrcr1`.)

### 2.2 Live Wall-Clock Evaluation (With Explicit Statistical-Power Caveats)

| Benchmark | Setup | Result | Statistical / Methodological Framing |
|---|---|---|---|
| **Live Duplicate H2H Arena (AIVAT)** | `600` pairs (`1,200` hands, 4×150 shards): Champion Split-Critic vs Static (both using `PFv4 + V15_gentle`) | **Raw: `+41.96 ± 73.54 BB/100`** (`z=1.12, p=0.26`, won 3/4 shards)<br>**AIVAT: `+23.31 ± 71.63 BB/100`** (`z=0.64, p=0.52`, won 3/4 shards) | **Positive directional signal + live latency/stability proof only — NOT statistically significant H2H superiority** (both 95% CIs straddle 0; AIVAT reduced CI width by only `2.6%`). |
| **Live Latency & SafeGadget** | `6,367` live postflop decisions across the 1,200-hand match | `p50=303ms`, `p95=711ms`, `p99=774ms`, `max=1,210ms`<br>SafeGadget: `eligible=2,053`, `active=837`, **`failed=0 (0.00%)`**, **`unconfigured=1,216 (59.2%)`** | Sub-second p99 stability with zero solver/gadget failures on protected River roots; Turn street roots remain unconfigured (Section 5). |
| **Live MultiSize LBR (`RB t=2`)** | `45` pairs (`90` hands completed before 55m cap), Champion Split-Critic (`V15_gentle`) | **`-5.25 ± 91.86 BB/100`** (`-52.5 mBB/h`, `95% CI [-97.1, +86.6]`) | **Underpowered lower bound**: directionally consistent with remediation of the pre-fix `+64.9 BB/100` collapse, but `N=90` lacks power to prove elimination statistically. |
| **4-Gate Audit (`audit_suite.py`)** | Gen-2 `flop_end_v17_cont` + Split-Critic (`128,128,640` fixed iters) | Gate 1 & 2 (Preflop/River MDF): **PASS**<br>Gate 3 (Suit Symmetry): **Flop/Turn `0.000000`**, River `2e-6`<br>Gate 4 (6/6 historic catastrophes): **`0.0%` PASS** | `3BP xr 9sQhTh` (`SPR=0.98`) `KsQd` jam dropped `31.5% -> 13.3%`, `AsAd 12.0% -> 7.8%`; converged `it=256` Static `V14-Champ` jams `KsQd 55.2%` (genuine low-SPR indifference). |

### 2.3 Gen-2 Calibrated Continuous ValueNets (`v17_cont`) & EQR Calibration Gate

Uncalibrated Gen-1 bootstrapping (`v16_cont`, trained from scratch on 6k Flop-Root samples without full-range replay) suffered severe EQR shrinkage (`MAE = 35.67 mPot`, `22-77 OOP +5.42 mPot`, `TT-AA OOP -12.13 mPot`), fabricating a spurious `+223 mBB/h` preflop boost for `22`. Gen-2 (`v17_cont`) warm-started from `V14u` with balanced full-range replay + `K=96/112` continuous trees and eliminated this failure:

| Model | Zero-Var 16-Spot `eval-flop-oracle` (`AvgEVL` BB/100) | In-Dist Exact `K=96` (`u_exact_*_hk`) MAE & EQR Gate (`< 3.0 mPot`) | Held-Out Exact 49×48 Continuous `K=96` (`holdout_cont_*_64_k96`) MAE |
|---|---:|---|---:|
| `flop_end_v14u_c48_r2` (Static Baseline) | 2.54 (`SRP 1.99 / 3BP 6.73 / Limp 1.31`) | `15.59 mPot` — `22-77: -0.29/-3.14` (**FAIL** IP), `TT-AA: +1.51/+0.58` | 39.14 mPot |
| `flop_end_v15_tourney_gentle` | 2.85 (`SRP 1.94 / 3BP 5.98 / 4BP 5.97`) | — | — |
| **`flop_end_v17_cont_c48_r2` (Gen-2)** | **2.51 (#1 Overall)** (`SRP 1.96 / 3BP 6.43 / Limp 1.25 / vsCBL 2.03`) | **`14.79 mPot`** (`-5.1%`) — `22-77: +0.03/-2.70`, `TT-AA: +1.41/+0.06` (**PASS**) | **38.93 mPot** |
| `flop_root_v14u_c64_r2` (Static Baseline) | — | `16.64 mPot` — `22-77: -1.25/-5.28` (**FAIL** IP), `TT-AA: +1.81/+1.54` | 69.58 mPot (`22-77 OOP -20.31`) |
| `flop_root_v16_cont_c64_r2` (Gen-1) | — | `35.67 mPot` — `22-77: +5.42/-0.07`, `TT-AA: -12.13/+7.46` (**FAIL**) | 58.96 mPot |
| **`flop_root_v17_cont_c64_r2` (Gen-2)** | — | **`20.17 mPot`** (`-43.5%` vs Gen-1) — `22-77: +1.13/-1.96`, `TT-AA: -0.30/+2.08` (**PASS**) | **58.38 mPot (#1, `-16.1%` vs `V14u`)** (`22-77 OOP -6.08`, `ALL +4.73`) |

*Methodological Caveat*: `eval-flop-oracle` benchmarks static 16-spot trees (proving zero static regression, not continuous dominance). On strictly held-out `holdout_cont_root_64_k96` (`N=64`, deep-SPR `PFv4` trees), all models exhibit `~2.9×` larger MAE than on mid-SPR `u_exact_root_hk`, and `flop_root_v17_cont` retains a residual signed bias (`22-77 OOP -6.08 mPot`, `ALL +4.73 mPot`), which constrains the claims permitted in Section 3 (Tier 3).

---

## 3. Verified Divergences from Conventional Poker / GTO Wisdom

To prevent neural approximation artifacts from being misrepresented as ground-truth game theory, every divergence below is explicitly tagged by **Evidence Tier**:
- **Tier 1 (Zero-ValueNet Exact Equilibrium)**: Solved to tight exploitability with zero neural networks in the game tree (`DepthLimit::None`, exact 44-River or full 49×48 Flop-to-River).
- **Tier 2 (Exact Turn / Neural-Backed Flop Observation)**: Observed in live continuous subgame solves (`Turn` exact 44-River or `Flop` ValueNet-backed); requires full-tree verification before claiming exact EV magnitude.
- **Tier 3 (Calibrated Neural Closed-Loop Preflop, `PFv4 -> PFv5b`)**: Reported **only** where shifts are cross-checked against our Tier-1 Zero-ValueNet Paired 49×48 Control; sign-contradicting neural artifacts are explicitly rejected.

---

### 3.1 [Tier 1 — Exact 44-River] Micro-Turn-Lead Explosion (`18%p`) & Check-Range Inversion on `7s 6d 4c 5s`

**Conventional Wisdom**: After BB calls an IP flop C-bet (`b250c/kb167c/`), conventional `50%p` solvers treat OOP leading on a 4-straight turn (`7s 6d 4c 5s`, `pot=834`, 200BB SRP) as a medium-frequency polarized donk where sets (`77`, `44`) check `100%` (unable to withstand raises) and flush draws (`AQs`, `KJs`) bet `82–96%`.

**Exact 44-River Continuous Equilibrium Discovery (`18%p` / `b150` Micro-Lead)**:

| BB (OOP) Hand | Category | Static `50%p` GTO | Continuous `18%p` Micro-Lead (Exact 44-River) | Shift vs Conventional Wisdom |
|---|---|---|---|---|
| **`9h8h`** | Nut Straight | `k 73% / b50% 27%` | **`Check 82%`** / `b18% 18%` | Nuts check **more** to protect the check range |
| **`8s7h` / `8h7h`** | 8-High Straight | `k 87% / b50% 13%` | **`b18% 62–68%`** | Lead frequency **5× higher** |
| **`8d8c`** | 8-Straight (double blocker) | `b50% 72% / k 28%` | **`b18% 99%`** | Pure block-lead |
| **`Ah3h` / `3d3c`** | Low Straight | `b50% 44–68%` | **`b18% 97%`** | Pure block-lead |
| **`7h7d`** | **Top Set** | **`Check 100%`** | **`b18% 89%`** | **0% → 89% inversion!** |
| **`4d4h`** | **Bottom Set** | **`Check 100%`** | **`b18% 59%`** | **0% → 59% inversion!** |
| **`Ah7d`** | Top Pair | `b50% 35% / k 65%` | **`b18% 71%`** | Lead frequency **2× higher** |
| **`AsQs` / `KsJs`** | **Nut/King Flush Draw** | `b50% 82–96%` | `b18% 59–64%` / **`Check 36–41%`** | Flush draws **shift into check** to defend spade rivers |
| **`QdJc`** | Pure Air | `b50% 64%` | **`b18% 97%`** | Hyper-cheap stab vs missed overcards |

**Game-Theoretic Mechanism (Verified via SB's Exact 44-River Counter-Strategy vs `b150`)**:  
Even when SB is armed with an aggressive over-pot counter-raise (`b1114`)—and executes it at `100%` with `9h8h`, `100%` with `AsQs`, and `80%` with `7h7d`—the `18%p` micro-lead needs only `~15%` folds to break even, yet forces SB's missed overcards (`KhQh` Fold `78%`, `JhTh` Fold `99%`) to fold immediately while trapping SB's medium-strength hands (`AA`, `KK`, `A7`, `A8`, `A3`) into `100%` pure calls unable to raise profitably. Across the 4-spot Micro-Turn-Lead Exact 44-River benchmark, enabling continuous micro-leads slashes true exploitability by **`-41.6%`** (`422.22 -> 246.75 mPot`).

---

### 3.2 [Tier 1 — Exact 49×48] 3-Bet Pot OOP `25%p` Small C-Bet Displacing `33%p` & Halving `QQ` Checks (`As Kd 7c`)

**Conventional Wisdom**: On `As Kd 7c` OOP in a 200BB 3BP (`pot=20bb, SPR=9.5`), static `33%/75%` solvers check a large share of underpairs (`QQ` ~40%, `JJ` ~35%) and medium pairs (`KQs` ~33%) because `33%p` is slightly too heavy for vulnerable medium-strength hands.

**Zero-ValueNet Exact 49×48 Full-Tree Verification (`enumerate_chance=true`, `merging_threshold=0.0`, `192` DCFR+ iters, `exploitability = 0.57% pot`)**:  
Comparing Static (`33% / 75%`) vs Continuous (`25% / 33% / 75%`) with **zero ValueNet**:

| OOP Hand / Aggregate | Static `33/75%` (Exact 49×48) | Continuous `25/33/75%` (Exact 49×48) | Verified Finding |
|---|---|---|---|
| **Overall OOP Root** | `k 17.2% / b33% 49.0% / b75% 33.8%` | **`k 11.7% / b25% 31.3% / b33% 22.9% / b75% 34.0%`** | Check drops `-5.5%`; `25%p` displaces `33%p` as primary small bet |
| **`QQ`** (Underpair) | `k 39.6% / b33% 44.9% / b75% 15.5%` | **`k 21.0% / b25% 45.5%`** / `b33% 19.3% / b75% 14.2%` | **Check frequency nearly halved** (`-18.6%`) |
| **`KQs`** (2nd Pair) | `k 33.0% / b33% 60.8% / b75% 6.1%` | **`k 20.7% / b25% 45.1%`** / `b33% 28.5% / b75% 5.7%` | Shifts decisively into `25%p` |
| **`AA`** (Top Set) | `k 22.5% / b33% 74.5% / b75% 3.1%` | **`k 13.6% / b25% 50.8%`** / `b33% 33.5% / b75% 2.2%` | Traps less, leads `25%p` |
| **`A5s`** (TP weak) | `k 20.8% / b33% 71.1% / b75% 8.2%` | **`k 14.2% / b25% 43.9%`** / `b33% 33.8% / b75% 8.1%` | Shifts into `25%p` |
| **`AKs/AKo` & `JTs`** | `b75% 84–86%` / `75.5%` | **`b75% 87–90%` / `74.6%`** | **Retain `75%p`!** (Not a pure 100% single-size `25%p` range bet) |

- **Exact Root EV Delta**: OOP EV rises from `+2.9726 bb` to `+2.9874 bb` (**`ΔEV = +0.74 mPot` / `+1.48 BB/100`**).  
- **Nuance**: When a single-size Critic selects `1S(0.25)` under leaf complexity penalty $\kappa_{\text{leaf}}$, the tree collapses into an almost-pure `25%p` range C-bet (`AA 94%`, `AK 91%`, `QQ 52%`). In the unconstrained multi-size 49×48 equilibrium, the true structural divergence is **not** abandoning `75%p` with `AK`/`JTs`, but **adding `25%p` to halve checks with `QQ`/`KQs`/`AA` and displace `33%p`** for a modest `+0.74 mPot` EV gain.

---

### 3.3 [Tier 1 — Exact 49×48 Falsification Check] Deep-Stack SRP Connected Flop (`7s 6d 5c`, `SPR = 39.5`) — Separating Real Deep-Stack GTO from Gen-1 Overbet Hallucination

**What Uncalibrated Gen-1 (`v16_cont`) Claimed**: Under the uncalibrated Gen-1 ValueNet (`flop_end_v16_cont`), `7s 6d 5c` (`pot=5bb, eff=197.5bb, SPR=39.5`) appeared to polarize heavily into a `150%p` overbet (`98s` `71%`, `43s` `59%`) while checking `AA` `95%`.

**Zero-ValueNet Exact 49×48 Verification (`enumerate_chance=true`, `merging_threshold=0.0`, `4.50M` nodes / `472M` infosets, `192` DCFR+ iters, `exploitability = 2.33%` pot on `33/75/150%` vs `1.78%` pot on `33/75%`)**:

| IP Hand (After OOP Check) | Static `33/75%` (Exact 49×48) | Continuous `33/75/150%` (Exact 49×48) | Tier-1 Verdict |
|---|---|---|---|
| **Overall IP C-Bet** | `k 27.1% / b33% 68.9% / b75% 4.0%` | **`k 25.7% / b33% 68.4% / b75% 4.9% / b150% 1.0%`** | **`33%p` overwhelmingly dominates (`68.4%`); `150%p` is only a `1.0%` tail!** |
| **`98s`** (Nut Straight) | `k 1.0% / b33% 89.8% / b75% 9.1%` | `k 1.7% / b33% 83.2% / b75% 11.1%` / **`b150% 4.0%`** | Gen-1's `71%` `150%p` **FALSIFIED** as neural deep-SPR extrapolation! |
| **`77`** (Top Set) | `k 1.8% / b33% 87.8% / b75% 10.4%` | `k 1.9% / b33% 82.4% / b75% 11.4%` / **`b150% 4.3%`** | Nut-tail `150%p` is real (`4.3%`) but minor vs `33%p` (`82.4%`) |
| **`43s`** (Low Straight) | `k 10.5% / b33% 83.4% / b75% 6.1%` | `k 8.3% / b33% 81.9% / b75% 8.1%` / **`b150% 1.7%`** | Gen-1's `59%` `150%p` **FALSIFIED** |
| **`94s`** (Double-blocker GS) | `k 18.4% / b33% 76.5% / b75% 5.1%` | `k 15.6% / b33% 76.8% / b75% 6.2%` / **`b150% 1.3%`** | Purely polarized bluff tail (`1.3%`) matching `98s`/`77` |
| **`AA`** (Overpair) | **`k 55.9%`** / `b33% 42.6% / b75% 1.5%` | **`k 52.0%`** / `b33% 46.2% / b75% 1.8%` / **`b150% 0.0%`** | **CONFIRMED** as genuine deep-stack GTO check-back (`>50%`, `0%` overbet) |
| **`AKs`** (Overcards) | **`k 76.8%`** / `b33% 23.2% / b75% 0.0%` | **`k 72.3%`** / `b33% 27.7% / b75% 0.0%` / **`b150% 0.0%`** | **CONFIRMED** high-frequency check-back (`>72%`) |

- **Exact Root EV Delta**: IP root EV shifts from `+0.3629 bb` to `+0.3670 bb` (**`ΔEV = +0.82 mPot` / `+0.41 BB/100`**).
- **Epistemic Lesson**: Tier-1 exact 49×48 verification proved **essential**: while high-frequency `AA`/`AKs` check-back (`52–77%`) and a pure nut-polarized `150%p` tail (`98s/77` `4.0–4.3%`, `AA/AK` `0.0%`) are genuine deep-stack GTO phenomena, the dramatic `71%` `150%p` frequency produced by Gen-1 `v16_cont` was a **neural ValueNet overbet hallucination at `SPR = 39.5`**. We therefore **reject** the claim of heavy `150%p` overbetting on `7s 6d 5c` and retain only the exact Tier-1 findings.

---

### 3.4 [Tier 1 — Zero-ValueNet Paired 49×48 Control] True Postflop EV Redistribution (`N = 64` Identical Trees)

To isolate how continuous postflop sizing shifts hand-class EVs with **zero neural ValueNet contamination**, we solved `64` identical 49×48 Flop-to-River trees twice (`max range diff = 0.0`): Static (`33/75%`) vs Continuous (`Critic`-planned Flop + Micro-Turn-Lead):

| Hand Class (`N=64` exact 49×48 trees, `K=52` paired) | OOP `ΔEV` (Cont − Static, mPot) | IP `ΔEV` (Cont − Static, mPot) | Structural Interpretation |
|---|---:|---:|---|
| **`TT–AA`** (Overpairs / Nutted) | **`+32.62 mPot`** | **`+12.92 mPot`** | Both players extract materially higher EV via geometric/overbet/small-C-bet sizing freedom |
| **`22–55`** (Small Pocket Pairs) | **`-14.17 mPot`** | `+6.71 mPot` | **OOP small pairs lose equity realization** under aggressive continuous Turn/Flop pressure |
| **`66–99`** (Medium Pairs) | `-6.82 mPot` | `+14.57 mPot` | IP gains flexibility; OOP medium pairs face tougher sizing pressure |
| **`AK/AQ/KQ`** (Unpaired Broadways) | `+1.16 mPot` | `-31.73 mPot` | IP unpaired overcards get taxed heavily by OOP Micro-Turn-Leads & check-raises |
| **`A2s–A9s`** (Suited Low Aces) | `-12.92 mPot` | `-47.36 mPot` | Vulnerable IP ace-highs bleed EV vs OOP continuous leads |

*Caveat*: This paired control used `K=52` subsampled ranges (`N=64` boards) to fit exact 49×48 solving budgets; magnitudes are directional indicators of the true sign of redistribution, not exact 1,755-flop population expectations.

---

### 3.5 [Tier 2 — Exact Turn Observations] Extreme Polarized Turn Donks (`3.5×` All-In Jam & `145%p` Flush Overbet)

In live continuous Turn solves (exact 44-River continuation, `max_raises=1` at Turn root):
- **Paired Turn `Kd 8c 5s 5h` (`50BB SRP`, `SPR=3.5`, BB called 75% Flop C-bet)**: Static `50%p` donks `88` (`78%`), `KQ` (`27%`), `5x` (`24–66%`), `76s` (`89%`). Continuous `TurnGP` abandons `50%p` completely, checks `88` (`100%` trap!) and `KQ` (`100%`), and invents a **`350%p` (`3.5×` pot) open all-in donk jam** pairing `5x` trips (`12–14%`) with high-equity draws (`7c6c` OESD `47%` AI jam, `9d7d` gutshot `17%`).
- **Flush-Completing Turn `Qs 8h 3s 4s` (`200BB SRP`)**: Static `50%p` checks `100%`; continuous `TurnGP` constructs a hyper-polarized **`145%p` overbet donk** exclusively with nut/high flushes (`AsKs` `14%`) while checking weak flushes (`7s5s` `100%`) and sets (`88` `100%`).

---

### 3.6 [Tier 3 — Calibrated Closed-Loop Preflop (`PFv4 -> PFv5b`)] Verified Shifts vs Rejected Neural Artifacts

Solving 200BB unraked HUNL preflop equilibrium (`br_gap = 0.297 BB/100`, `SB EV = +16.00 BB/100` vs `PFv4 +15.81 BB/100`) on `2,400` exact 1,755-Flop targets from calibrated `flop_root_v17_cont_c64_r2` (`val_MAE = 2.51 mPot`):

- **Macro Frequencies (`PFv4 -> PFv5b`)**:
  - `SB Root`: Open `75.6% -> 76.9% (+1.3%)`, Limp `14.0% -> 12.7% (-1.3%)`, Fold `10.4% -> 10.4% (0.0%)`.
  - `BB vs 2.5x`: 3-Bet `21.1% -> 20.5% (-0.5%)`, Call `49.1% -> 49.9% (+0.8%)`, Fold `29.8% -> 29.6% (-0.2%)`.
  - `SB vs 3B`: 4-Bet `7.1% -> 6.9% (-0.2%)`, Call `30.7% -> 30.9% (+0.2%)`, Fold `62.2% -> 62.2% (0.0%)`.
- **Verified Shifts (Cross-Checked Against Tier-1 Control)**:
  1. **Small Pairs (`22–55`) Lose Preflop EV (`-23.8 SB / -39.2 BB mBB/h`)**: Completely reverses Gen-1's spurious `+223 mBB/h` shrinkage artifact and **matches the negative sign of our Tier-1 Zero-ValueNet Paired 49×48 Control (`-14.17 mPot` OOP)**.
  2. **BB Shifts Suited Connectors & Suited Wheels from 3-Betting into SRP Flat Calls**: `BB vs 2.5x` 3-bet rate drops **`-5.0%`** on Suited Conn/Gap (`87.1% -> 82.1%`, e.g., `97s -21%`, `T9s -17%`, `J8s -17%`, `43s -16%`) and **`-5.6%`** on Suited Wheel/A9s-A2s (`52.4% -> 46.8%`, `A3s -18%`, `A5s -13%`), while BB EV rises on `97s (+24.1 mBB/h)`, `86s (+20.9)`, `96s (+17.9)`, `SuitedConn (+8.0)`. This aligns mechanistically with BB gaining equity realization in deep SRPs via Micro-Turn-Lead and continuous Turn donking.
- **Explicitly Rejected Neural Artifact (`TT–AA` EV Drop)**:
  - `PFv5b` outputs a nominal EV drop on `TT–AA` (`-30.9 SB / -74.5 BB mBB/h`, `AA -103.9 / -129.9 mBB/h`), which **directly contradicts** our Tier-1 Zero-ValueNet Paired 49×48 Control (`TT–AA OOP +32.62 / IP +12.92 mPot`). We attribute this to residual high-SPR outlier smoothing in `flop_root_v17_cont` (`val_MAE 20.17` vs `V14u 11.9 mPot` + `-7.0 mPot` Limp `AA` bias in `preflop_flop_avg_v5b`) and **explicitly reject** any claim that continuous postflop sizing reduces `AA–TT` preflop EV.

---

## 4. Invariance, Safety & Audit Verification

- **Suit Permutation Symmetry & Private-Info Non-Leakage**: `exact_L1 = xproc_L1 = 0.000000` on Two-Tone Flop, Monotone Flop, and Turn `can_donk` (`0.000002` on River off-board); all feature extractors and Critic proposals strictly enforce `hero_hand = None`.
- **Pot-Scale & Independent Affine Invariance**: `PDRCR002`, `HuUtilityCurve`, `PDRVN016-ICM`, and `PDRPFVN3-ICM` remove all raw chip-scale features and normalize each player's utility independently on $[0, u_{\max,p}]$, guaranteeing exact invariance under independent positive affine utility transforms $(a_O u_O + b_O, a_I u_I + b_I)$.
- **MDF Monotonicity & Historic Catastrophe Floor**: Monotonic fold/call/raise progression across Preflop 3-bet (`600..1400`), 5-bet (`4500..12000`), and River (`0.25p..4.00p`) sweeps; `0.0%` regression across all `6/6` historic catastrophe spots.

---

## 5. Honest Limitations, Blind Spots & Operational Risks

1. **Statistical Power & Live Arena AIVAT Repair**: The historical 1,200-hand live duplicate H2H match (`+41.96 ± 73.54` Raw / `+23.31 ± 71.63` AIVAT, `VR = 1.054×`) and 90-hand MultiSize LBR (`-5.25 ± 91.86`) have 95% CIs that include zero; at pre-fix variance, detecting a `10 BB/100` edge at `80%` power requires `~126,000` hands (`10,000` hands only detects `~35 BB/100`). Code audit traced the weak `1.054×` AIVAT VR to skipping preflop (`st_idx == 0`), an arithmetic bug on opponent facing-bet commitment, and a 100%-call check-down bet heuristic. The arena harness has now been upgraded in code to **Solver-CFV `Q-AIVAT`** (solver `action_ev_at_node`—now strictly conditioning `own_reach` on each action's average strategy $\sigma(h,a)$ whenever a range-dependent learned leaf evaluator is attached—exported at target live nodes & fallback roots across both Hero and `fast`/`match` Villains, `NaN` marking on zero-compatible-mass combos, preflop action CV, coupled duplicate preflop equity RNG, separate Hero vs Villain postflop latencies, per-street Solver-Q coverage telemetry, and **Independent Frozen-Pilot Split Student-$t$ 95% CIs** that fit & freeze $\hat{\beta}_{\text{pilot}}$ exclusively on the pilot prefix `[0..n_pilot)` and evaluate strictly IID zero-covariance adjusted pairs on the disjoint suffix `[n_pilot..N)`, with zero-fit EV Student-$t$ fallback for `N < 24`; calibrated in unit tests across both Gaussian (`N=32`) and skewed/sparse poker-like heavy-tail mixtures (`N=120`), subject to standard finite-sample CLT limits on ultra-sparse discrete events), awaiting fresh confirmatory runs.
2. **SafeGadget Coverage (`Match` Mode Resolved; `FastEval` River Subsampling Caveat)**: In the pre-hardening 1,200-hand match (`eligible=2,053`), `1,216` (`59.2%`) Turn street roots were `unconfigured`. Wiring `--safe-turn-vnet` (`turn_root_v9_cont_c48_r2.pdrvn`, margin `0.015`) into Match mode resolved this gap: a 30-hand hardened verification match (`155` decisions) achieved **`eligible=48, active=48 (100.0%), failed=0, unconfigured=0`** (`p50=309.7ms, p95=918.5ms, p99=1,176ms`). In `FastEval` mode (`max_range_combos_turn = Some(300)`), `TurnRiverBridge` skips subsampled River roots unless `--safe-river-vnet` is also supplied (`203/369` active in 200-hand FastEval H2H, `p50=203.8ms, p95=419.0ms`).
3. **Legacy Turn Critic (`plan_critic_v3.pdrcr1`) Format Caveat (Resolved by `PDRCR002-ICM` v3.3)**: The 200BB standalone Turn Critic `plan_critic_v3.pdrcr1` uses `PDRCR001`, whose `feat[83] = ln(pot/1000)/4` is not strictly pot-scale invariant (potentially OOD on `15,000+` chip pots) and predates the A1/B1 `+V` counter-check label updates. Unified **`turn_critic_v33_icm.pdrcr2`** (Section 6.3, auto-enabled across all formats) resolves pot-scale invariance to `0` ULPs and reaches **`471.93 mPot`** across all 16 spots in **`0.61ms`** (down from `v3.2`'s `477.08 mPot`), though its overall Turn loss at `650ms` still trails `plan_critic_v3.pdrcr1`'s `453.59 mPot` at `400ms` on pure 200BB ChipEV spots.
4. **Champion Deployment Mismatch**: The 1,200-hand live H2H and 90-hand LBR runs evaluated static-trained `V15_gentle` rather than newly calibrated Gen-2 `flop_end_v17_cont_c48_r2`; end-to-end live H2H verification of `v17_cont` remains future work (a 200-hand FastEval sanity run with `v17_cont + Turn SafeGadget + Turn max_raises=2` confirmed latency stability at `p50=203.8ms, p99=427.2ms`).
5. **Low-SPR Convergence & Ultra-Low-SPR Robustness**: Turn street roots now default to `max_raises = 2` (unlocking Turn 3-betting in Pass 2), and an ultra-low-SPR (`SPR < 0.10`, e.g. `SPR = 0.0667` in Hyper-Turbo SNG) `clamp(0.10, spr)` panic in `PDRCR002` candidate encoding—along with short-stack `< min_bet` guards in `HuUtilityCurve` and probe actions—was fixed and regression-tested (`pdrcr002_icm_ultra_low_spr_no_panic`). Low-SPR 3BP check-raise defense spots (e.g., `9sQhTh`, `SPR=0.98`) remain sensitive to live iteration budgets (`KsQd` jam `13.3%` at `it=128` vs `45–55%` at `it=256`).
6. **Residual Deep-SPR Neural Smoothing**: `flop_root_v17_cont` exhibits `58.38 mPot` MAE and `+4.73 / -6.08 mPot` residual signed bias on deep-SPR held-out continuous trees (`holdout_cont_root_64_k96`, `N=64`), explaining the spurious `AA` EV drop in `PFv5b`.
7. **No 3-Way+ Postflop Support**: Postflop optimization and `HuUtilityCurve` strictly assume heads-up continuation trees.

---

## 6. Tournament Extension: 6-Max MTT + ICM / FGS / Satellite / PKO + Continuous Sizing

### 6.1 Unified Non-Zero-Sum General-Utility Architecture (`HuUtilityCurve`)

Tournament postflop play breaks every zero-sum assumption of ChipEV solvers: busting hurts far more than doubling helps (Malmuth-Harville ICM / FGS-1/2), extreme satellites impose flat ceiling caps where extra chips have near-zero marginal utility, PKO / Mystery Bounties introduce sharp jump discontinuities at stack-off elimination (`s_i = 0`), and cash rake creates piecewise-linear cap kinks.

We unify all six regimes (ChipEV, 3..9-max MH-ICM, FGS-1/2, Extreme 4..10p Satellites, Capped Rake, and PKO/Mystery Bounty) through a single player-independent 1D payoff curve **`HuUtilityCurve`** (`65` knots + exact 2D feasible payoff convex hull $\operatorname{conv}(\Gamma)$ + exact jump amplitudes) powering three strictly independently affine-invariant neural modules:

- **`PDRVN016-ICM` (`flop_end_v16_icm_v2_ef`, `flop_root_v16_icm_c64_r2`)**: Warm-started from calibrated `v17_cont` (`PDRVN014`) with a zero-initialized, bias-free `TourneyAdapterV16` (`+3.5–3.7%` params): unbounded `14`-dim per-player risk invariants $\kappa_{v16}$ (zero `w_oop - w_ip` coupling), Curve-Native non-zero-sum GameHead, Smooth Ceiling Warp, Coupled PKO Step Head, and exact 2D $\operatorname{conv}(\Gamma)$ convex-hull projection.
  - **Flop-End (`flop_end_v16_icm_v2_ef`, Hardened Gen-2)**: Trained on exact ChipEV replay + **`3,725` exact 49×48 6-regime `.pdrtc2` samples** (expanded from `2,035` via shards `e+f`, `+83%`) with an explicit **interior range-mean Huber loss (`--range-mean-weight 0.50`)** on $(\bar{v}_O, \bar{v}_I)$. Slashed Layer 2B NLockBR from `4.82%` to **`4.15%` (`-57.1%` vs `V14u`)**, beating `V14u` on all `8/8` spots, and cut `G5 OOD Mystery Bounty PKO` from `1.92%` to **`0.81%` (`-96.7%` vs `V14u`)**.
  - **Flop-Root (`flop_root_v16_icm_c64_r2`)**: Trained on `63,441` ChipEV replay + `13,494` (`12,145` tr / `1,349` va) 6-regime `.pdrtc2` Flop-Root samples -> `ce_val 0.0189 -> 0.0199`, `tn_val 0.3523 -> 0.0433 (-87.7%)` (`icm -63.3%`, `fgs -61.9%`, `sat -73.4%`, `rake -14.4%`, `pko -95.7%`).
- **`PDRPFVN3-ICM` Gen-2 (`preflop_flop_avg_v3_icm_gen2`) — Reopened for Clean Gen-3 Re-Distillation**: Warm-started from `preflop_flop_avg_v5b_cont` (`PDRPFVN2`) with a zero-initialized `PreflopIcmAdapterV3` (`24.3K` params) and 2D $\operatorname{conv}(\Gamma)$ projection, trained on `24,210` ChipEV + `7,048` 6-regime targets (after dropping `152` extreme `d_eff ~ 0` outliers: `99` PKO + `53` Sat). **Post-Audit Defects Caught & Fixed in Code**: Audits caught defects across preflop harvesting, FGS/side-pot settlement, tree action/contender generation, flat-utility `HuUtilityCurve` normalization, 2-player & 3-player showdown/HuFlop conservation, folded-bystander conditioning, counterfactual reach masking, and split/sidecar provenance—all are now fixed in code (`with_table_seat_order`, 2D-frontier `(max_ante, max_live)` bitmask FGS recursion exact across crossing ante/live eligibility sets for all `k = 1..=9` + no-impossible-steal Case C, explicit `d_eff == 0` constant-utility preservation in `HuUtilityCurve` / `PreflopFlopAvgNet` / `mtt_preflop.rs` / G6 with zero fictitious equity on flat payouts, exact `f64` antisymmetric `AllIn2` + `conv(Gamma)` `f64` 2p/3p closure conserving all 2-player and 3-player games to `< 1e-12 * Pool` across `Deterministic`/`AllIn2`/`AllIn3`/`HuFlop` under both `PDRPFVN3-ICM` and legacy `PDRPFVN1/2`, conditionally-normalized `Exact3WayClassTable` over 260 suit-balanced boards with coprime assignment coverage, exact 3-seat folded-bystander conditioning in `AllIn2`, single-seat zero-own-reach CFR preservation, payout-independent action topology + prospective-wager `<= 3` contender admission synchronized across both `mtt_preflop.rs` and `icm_preflop.rs`, `settle_side_pots_exact` + universal external `dead_pot`, fail-fast harvesting error propagation, full-bijection + unconditional zero-reach range/reach/utility-validated `audit_mtt_leaf_g6_backup`, global cross-role Union-Find provenance + canonical order-invariant physical-board partitioning across ChipEV + Tourney/ICM, streaming atomic `.pdrmanifest.json` complete-inventory binding covering `.pdreq`/`.pdreq2`/`.pdrtc2`/`.pdrtie`/`.pdrsob`/`.pdrtgrp`/`.pdrgrp` + embedded primary SHA-256 in `PDRTGRP2` & `.pdrgrp` v3 + exception-only validation) and unit-tested; Gen-2 checkpoints remain frozen pending clean Gen-3 re-distillation.
- **Unified `PDRCR002-ICM` v3.3 Flop & Turn Critics (`flop_critic_v33_icm.pdrcr2`, `turn_critic_v33_icm.pdrcr2`)**: Trained jointly on **`20,000` groups / `361,425` evaluated candidate plans** (`10,000` Flop + `10,000` Turn, adding `8,800` 6-regime groups backed by `flop_end_v16_icm_v2_ef`). *(Post-audit parity fixes: offline Turn Critic training now sets `eval_max_raises = Some(2)` so candidate scoring trees actually build and solve reachable `Bet -> Raise -> Re-raise` paths while online scouting stays fast at `1`; Turn benchmark/reference, inner `+V <= 0.50P`, Critic inference `+V`, and physical-seat-order FGS/PKO utility builders are synchronized in code. Historical v3.3 numbers below reflect pre-patch `max_raises = 1` Turn labels and benchmark; clean v3.4 Critic retraining is pending.)*
  - Flop val: `top1 28.8% -> 31.0%` (`29.0% -> 34.7%` on 200BB ChipEV), 6-regime ICM regret **`12.35 -> 10.05 mPot (-18.6%)`**.
  - Turn val: `top1 16.8% -> 18.4%`, 6-regime ICM regret **`21.71 -> 19.33 mPot (-11.0%)`**.

---

### 6.2 Full 6-Layer Non-Circular Tournament Evaluation (`eval-tourney`, Hardened Live-Critic Stack)

*(Note on CLI audit logs: raw column headers `V15_NLBR%` / `TourneyAgent(V15)` in Layers 2B, 4A, 4B, and 5 correspond to **`flop_end_v16_icm_v2_ef.pdrvn`** passed via `--v15-vnet`. Layers 4A, 4B, and 5 now run with **LIVE `flop_critic_v33_icm.pdrcr2` + `turn_critic_v33_icm.pdrcr2`** (`FlopCritic=true TurnCritic=true`), and all Layer 4A/4B `p`-values are two-sided.)*

| Layer | Protocol & Evaluation Target | Key Result (Hardened `V16_v2_ef` + `PFVN3_gen2` + Live v3.3 Critics) | Baseline / Reference | Verdict |
|---|---|---|---|---|
| **2A & 3** | Zero-Var Multi-Pos Preflop `NashConv` + HRC/GTOW (`PFVN3_gen2`) | 6-max 30BB+Ante ChipEV `NC=0.0142%`, RFI `26.1 < 30.2 < 36.5 < 47.1%`; 4-max Sat 12BB Defend `1.6%` (HRC `<15%`); 4-max FGS-1 Jam `15.4% -> 41.8% (+26.4%)`; Live HU-w/Bystanders `NC=0.0160%` (`1.58s`) | **Gap**: 3-max Bubble `[50/30/20]` 50BB BTN Open+Jam `42.5%` vs HRC `~70–95%` | **PARTIAL PASS** (HRC bubble coercion gap open) |
| **2B** | 8 Unseen Exact 49×48 ICM/Sat/Bubble/Rake Spots (`it=96`) | Mean NLockBR **`4.15%`** (down from `4.82%`), Mean TVD **`0.149`** (`sat_lock_90v12 4.01 -> 1.36%`, `sat_lock_12v90 3.76 -> 3.15%`, `sat_clash 9.79 -> 8.66%`, `ft_6max 2.92%`, `cash_rake 5.37 -> 5.15%`) | `V14u`: `9.66%` NLockBR / `0.337` TVD (**`-57.1%` NLockBR / `-55.8%` TVD**; beats `V14u` on **8/8 spots**!) | **PASS** |
| **4A** | Single-Hand Duplicate `$EV` Arena (1,000 hands/spot; **LIVE `Flop+Turn v3.3 Critics`**) | **4-max Sat `[45,16,14,10]`**: **`+90.74 ± 42.51 %pool/100h`** (`z=+4.18`, two-sided **`p < 0.0001`**); **3-max Bubble `[50,30,20]`**: `+30.19 ± 62.71` (`z=+0.94`, two-sided `p = 0.3453`) | `ChipEV Agent (V14u)`; avg decision `1006–1124ms` | **PASS on Sat (`p<1e-4`)**; directional on Bubble |
| **4B** | Seat-Permuted 3-Max Hyper-Turbo SNG (`360` historical SNGs; **pre-repair harness**) | **Focal Entrant ROI (historical pre-repair)**: ChipEV invading 2 Tourneys = **`-11.00% ± 11.90%`** (`Tourney +5.50% ± 5.95%`, `ΔROI = +16.50% ± 17.84%`, `z=+1.81`, two-sided `p = 0.0699`; note `ΔROI = -1.5 × Focal`, algebraically dependent); Tourney invading 2 ChipEVs = **`-0.58% ± 10.57%`** (`z=-0.11`, `p = 0.9138`) | Historical run & initial Martingale VR smoke test **remain withdrawn as confirmatory ROI evidence**. Harness code has been updated with exact unquantized preflop solving (payout-independent common action topology verified via `assert_same_action_topology`, synchronized `highest_live_bet`/closing checks, legal short-stack & forced-blind calls, common outstanding-live-wager `<= 3` contender invariant across both `mtt_preflop.rs` and `icm_preflop.rs`), exact 52-card 3-player joint private-hand measure across `Deterministic`/`AllIn2`/`AllIn3`/`HuFlop` backed by conditionally-normalized `Exact3WayClassTable` (conserving 2-player and 3-player games to `< 1e-12 * Pool` under arbitrary reaches, constant utilities, and multi-iteration CFR) + exact 3-seat folded-bystander conditioning in `AllIn2` + single-seat zero-own-reach CFR, canonical `settle_sng_showdown_exact` / `settle_side_pots_exact` (communal dead antes, layered individual antes, external dead pots, live side pots, starting-stack simultaneous-elimination ranking), FGS-aligned 3-max→HU blind transition, 2D-frontier `(max_ante, max_live)` bitmask FGS (`k = 1..=9`, exact on crossing ante/live eligibility sets) + no-impossible-steal Case C, exact `with_table_seat_order`, and `< 1e-12` exhaustive Flop/Turn Martingale verification. | **HARNESS UPDATED IN CODE (AUDIT & RE-RUN PENDING)** |
| **5** | Zero-Leak ICM-LBR (`200` hands/agent; **pre-repair legacy & R1 runs withdrawn**) | Historical runs (`-43.70` / `-168.17` and R1 `-30.95` / `-88.38 %pool/100h`) **remain withdrawn as exploitability evidence** (sequential board-first sampler bias, zero-probability ChipEV `b220c` root, uncalled-chip lookahead bug, probe cache divergence). | Replaced in code with **Common-Root Postflop Robustness Test** (identical `0.05`-purified Tourney `b220c` ranges injected into both defenders via `set_custom_preflop_ranges`, exact O(1326) joint-conditional deal sampler, BOTH initial `Fold`/`Call` AND lookahead continuations routed through `HunlState::apply_action` + 1-chip shove support—directly unit-tested via `icm_lbr_action`, isolated probe namespaces `solve_purpose = 3/4`, `FlopGamePlanCacheKey.is_probe`, and dedicated `probe_icm_preflop_cache`/`probe_preflop_offtree_cache` with canonical-key live read-through, authoritative live-history precedence over stale probes, & dependent probe invalidation on live execution—certified under deterministic iteration counts; wall-clock truncation remains budget-dependent, bit-exact 1,326-combo `purified_policy_matrix_1326`, reporting **Paired LBR Deviation-Gain Difference**). | **HARNESS UPDATED IN CODE (AUDIT & RE-RUN PENDING)** |
| **6 (G1)** | Independent Positive Affine Utility Invariance | `VNet = 1.18e-5` (`f32` quantization at `u_fold = -11.2`), **`PFVNet = 0.00e0`**, **`CriticFeat = 0.00e0`** (full `Q_theta` unit test = `0` ULPs) | Legacy `PDRVN015` fails (`w_oop - w_ip` coupling) | **PASS** |
| **6 (G6)** | `mtt_preflop.rs` + `PFVN3_gen2` Per-Leaf $\operatorname{conv}(\Gamma)$ & Live CFR Backup Conservation | `max_hull_err = 0.00e0` (zero upper-bound clipping); `mtt_preflop.rs` exports `lf.leaf_mean_uo/ui` and `lf.leaf_bystander_u` **directly from live CFR `vals[nid][s]`**, audited via shared `audit_mtt_leaf_g6_backup` propagating hard `Err` on failure (independently rebuilding the expected `HuFlop` leaf set for exact 1-to-1 key/metadata bijection, validating seat bounds before indexing, reconstructing leaf reaches and OOP/IP 169-class ranges from `sol.decisions` unconditionally including strict zero-support `<= 1e-12` range & `<= 1e-12` reach invariants on zero/near-zero reach leaves, checking BOTH re-evaluated and exported means against uninterpolated `HuUtilityCurve`—including centered flat-utility curves and production FGS-1—`< 1e-12 * pool` direct conservation for all `N >= 2`, `< 1e-10 * pool` independent **per-seat** bystander parity for `fgs_depth == 0` and `< 1e-4 * pool` for uninterpolated FGS vs 17-pt, mutation-tested against bystander swaps, out-of-bounds seats, reach-masking, duplication, deletion, and reached & zero-reach range/reach/utility corruption) | **Exact 2p/3p, Exact `N = 2..=9` Flat, vs `N >= 4` Contested Scope**: all 2-player and 3-player preflop trees share exact `f64` 52-card private-hand measures across `Deterministic`, `AllIn2` (exact `f64` antisymmetric equity/tie accessor), `AllIn3` (conditionally-normalized `Exact3WayClassTable`, `260` suit-balanced boards normalized to exact `1.0` per unordered class triple), and `HuFlop` (`f64` $\operatorname{conv}(\Gamma)$ closure + explicit flat-utility preservation under both `PDRPFVN3-ICM` and legacy `PDRPFVN1/2`), conserving root `sum_ev == Pool` to `< 1e-12 * Pool` under arbitrary reaches, flat utilities, and multi-iteration CFR; furthermore, constant-baseline shift decomposition (`U = u_floor + Delta_U`) makes EVERY flat tournament (`N = 2..=9`, both `PDRPFVN3-ICM` and legacy `PDRPFVN1/2`) exact (`sum_ev == N * p0`, `NashConv == 0.0000%`), while `AllIn2` folded bystanders also use exact 3-seat mutual exclusion against `(p0, p1)` for all `N >= 3`. For `N >= 4` non-flat games, external folded seats beyond the 3-seat group retain factorized pairwise `m_excl` card removal on the contested surplus `Delta_U` (introducing a `~0.3%–0.8%` root conservation residual on 5–6 player bubble/satellite tables, while per-leaf G6 conservation remains `< 1e-12 * Pool`). | **PASS (Bijection, Bounds, Zero-Reach Range/Reach/Utility, Hull, `N = 2..=9` Flat Exactness, FGS-1 & Exact 2p/3p Conservation); Disclose `N >= 4` Non-Flat External `m_excl` Residual** |

#### Layer 6 OOD Exact 49×48 Gates (`G2–G5`): Honest `V16_v2_ef` vs Legacy `V15_gentle` vs `V14u`

| Gate & Strictly Unseen OOD Regime | Oracle NC% | `V16_v2_ef` NLockBR (v1) | Legacy `V15_gentle` NLockBR | `V14u` ChipEV NLockBR | `V16_v2_ef` / `V14u` TVD |
|---|---:|---:|---:|---:|---:|
| **G2 ChipEV** (`As7d2c`, `SPR=4.5`) | `2.04%` | `4.44%` (`4.48%`) | `4.05%` | **`3.85%`** | `0.201 / 0.200` |
| **G3 OOD 10-Left/8-Seat Sat** (`Kd8h3c`) | `1.22%` | `9.33%` (`7.94%`) | **`7.13%`** | `8.48%` | `0.250 / 0.213` |
| **G4 OOD 9-Max WSOP FT + FGS-2** (`Jh9s5d`) | `1.47%` | `5.49%` (`5.20%`) | **`3.99%`** | `8.41%` | `0.240 / 0.325` |
| **G5 OOD Mystery Bounty 25% PKO** (`Ts7h4s`) | `0.09%` | **`0.81%`** (`1.92%`, `-96.7%` vs V14u) | **`0.62%`** | `24.84%` | **`0.040`** / `0.764` |

**Honest Architectural Finding (`V16_v2_ef` vs `V15_gentle` on Flop-End)**: Adding interior range-mean Huber loss (`--range-mean-weight 0.50`) and expanding exact 49×48 6-regime Flop-End training data to `3,725` samples drove major gains on Layer 2B (`4.82% -> 4.15%`, beating `V14u` on all `8/8` spots) and `G5 OOD Mystery Bounty PKO` (`1.92% -> 0.81%`, approaching `V15_gentle`'s `0.62%`). However, `G3_OOD_Sat10` (`K=96`) regressed modestly (`7.94% -> 9.33%`) due to `K=44` sparsity shift on shards `e+f`, and a `V14u`-warmstart ablation (`v2_v14u` vs `v2_ef`) confirmed that the remaining `G2/G3/G4` margin vs `V15_gentle` is architectural (1D `tau_pred` equality projection in `V15` vs unconstrained 2D $\operatorname{conv}(\Gamma)$ interior + 6-regime capacity in `V16`), not backbone initialization. Exact `p_tie + u_tie` tie-curvature anchoring (`u0_p = eq_p + p_tie_p * (u_tie_p - 0.5)`) and exact clipped `conv(Gamma) ∩ [0, hi_o] × [0, hi_i]` projection (`clipped_hull_2d()` in `.pdrtc2` + vectorized GPU-native Liang-Barsky + 4-box-line intersection in `model_v16.py` handling both clipped and legacy unclipped hulls identically) are now wired end-to-end across Rust (`icm.rs` + `equity_features.rs` River/Turn/Flop + `.pdrtie` sidecars + `value_net.rs` matching `model_v16.py` evaluation order & `f32`-aligned KO-knot endpoint snapping) and Python (`train_v16_tourney.py` with strict `.pdrtie` `street_tag`/size/mixed-shard validation + `model_v16.py`), and verified via a **live cross-language PyTorch↔Rust fixture parity gate** (`pdrvn16_pytorch_rust_bit_parity_gate`, tolerance `< 1e-5`, non-zero random adapters) across **8 positive-SPR cases** including ChipEV (`As7d2c`, `SPR=4.50`, `max_err = 3.58e-7`), 5-max Bubble ICM (`KhQd7s`, `SPR=2.50`, `2.38e-7`), high-tie positive-SPR concave satellites (`7s7h7d`, `SPR=1.50`, `max_p_tie=0.216`, `u_tie=0.593`, `1.79e-7`; `AsKsQs`, `SPR=2.00`, `max_p_tie=0.149`, `u_tie=0.602/0.590`, `2.98e-7`), two-tone PKO Mystery Bounty (`Ts7h4s`, `SPR=2.25`, `9.54e-7`), extreme Bubble ICM clipped `conv(Gamma) ∩ box` boundary projection (`As7d2c`, `SPR=6.00`, `1.19e-7`), extreme Mystery Bounty PKO boundary projection (`Ts7h4s`, `SPR=2.25`, `max_err = 3.34e-6`), and ultra-low-SPR PKO KO-knot boundary (`Kd8h3c`, `SPR=0.10`, `1.79e-7`, after upgrading `fast_exp_neg`/SIMD SiLU from truncated degree-3 Taylor to degree-5 Chebyshev minimax with `~1.21e-7` max absolute `f32`-coefficient polynomial error on `[0,1]` and `< 5e-6` total `f32` relative error over `[-80,80]`, measured `3.84e-6` max across 16M sweep and `2.48e-6` at `v=60`, independently verified `< 1e-5` under both native SIMD and forced scalar execution), ready for `V16.1 + u_tie` retraining pending audit sign-off.

---

### 6.3 Unified `PDRCR002-ICM` v3.3 Continuous Sizing Benchmarks (OOD `G7` + Flop/Turn Rich Oracles)

#### Gate `G7`: Strictly Unseen OOD Continuous Sizing (`V16_v2_ef + PDRCR002-ICM v3.3`) vs `Base0 (50%)` & True `Base1 (33%/75%)` (`it=96`)

| OOD Spot | OrcNC% | `Base0(V14)` | `Base0(V16)` | **`Base1(V14)`** | **`Base1(V16)`** | **`V16 + v3.3 Critic`** | Critic Plans (OOP / IP) |
|---|---:|---:|---:|---:|---:|---:|---|
| **10-Left/8-Seat Sat** (`Kd8h3c`) | `1.84%` | `13.30%` | `19.30%` | `12.58%` | `27.25%` | **`12.18%`** (`-55.3%` vs B1_V16; v1: `8.52%`) | `NoDonk+XR1.55` / `1S(AI)` |
| **Mystery Bounty 25% PKO** (`Ts7h4s`) | `0.02%` | `40.72%` | `5.12%` | `27.22%` | `4.67%` | **`2.29%`** (`-91.6%` vs B1_V14, **`-51.0%` vs B1_V16**; v3.2: `2.13%`) | `Donk1.00+XR1.25` / `1S(AI)` |

*(On Mystery Bounty PKO, `V16_v2_ef` cuts `Base1` from `27.22%` [`V14u`] and `6.90%` [`V16 v1`] down to `4.67%`, and adding `PDRCR002-ICM v3.3` delivers a further **`-51.0%`** reduction to **`2.29%`** [`-91.6%` vs `Base1(V14)`].)*

#### Unified Flop & Turn Critic Non-Circular Benchmarks (Apples-to-Apples Settings Disclosed)

- **Flop (`bench-flop-gameplan`, `suite=core`, `8` spots [7 ChipEV + 1 ICM])**:
  - `flop_critic_v32_icm.pdrcr2` + `V16 v1` (`K=96`, `oracle_it=128`, `650ms` equal budget): **`14.22%` (#1 overall)** — beating `Base0 (25.95%)`, `Base1 (23.81%, -40.3%)`, `Freq (16.57%)`, `GP-v1 (14.59%)`, and online `GP-v2 (14.73%, -3.5%)` in **`1.35ms`** scout time (`icm_bub_k72`: `Base1 21.34% -> ModeC 14.26%`).
  - `flop_critic_v33_icm.pdrcr2` + `V16_v2_ef` (`K=48`, `oracle_it=96`, `650ms` equal budget): **`17.36%`** (**`-33.2%` vs `Base1 26.00%`**, beating `Base0 30.12%`, `Freq 18.20%`, and `GP-v1 17.59%`, within `+2.2%` of online `GP-v2 16.99%` in **`2.37ms` [`174×` faster]**). Beats online `GP-v2` on `srp_dry_a72` (`16.76 vs 17.10%`), `srp_low_765` (`17.05 vs 21.71%`), `srp_pair_qq6` (`18.55 vs 19.23%`), and `icm_bub_k72` (`17.20 vs 18.41%`, `Base1 21.47%`), with a single flagged outlier on `3bp_ak7` (`21.75%` vs `GP-v2 14.87%`, oversizing `1S(1.60)/1S(1.35)` vs geometric `0.91`).
- **Turn (`bench-turn-gameplan`, `suite=all`, `16` spots, Exact 44-River Continuum, `650ms` budget, strict `PDRCR002`, measured at pre-patch `max_raises=1`)**: **`turn_critic_v33_icm.pdrcr2`** improves from `v3.2`'s `477.08 mPot` (`0.85ms`) to **`471.93 mPot`** (`-7.6%` vs `BaseTurn 510.92`, `+2.7%` vs online Mode B `459.41`, in **`0.61ms`** scout time!). Most notably, it flips our worst Turn ICM spot **`T_C1_ft_asym_bub`** from `535.34 -> 474.72 mPot (-60.6 mPot)` — **beating BOTH `BaseTurn (499.33)` and online `Mode B (489.53)`** (`micro_lead_9746_str 410.74 -> 211.05 [-48.6%]`, `T_D1_kink 573.85 -> 546.37`, `T_D3_3bp_kink 739.06 -> 691.83`). Remaining Turn ICM weak spots: `micro_lead_icm_t857` (`394.61` vs `Mode B 261.99`) and `T_C3_mutual_bf` (`747.45` vs `Base 719.77`). *(Bench/reference/generator are now patched to propagate `max_raises = 2` for subsequent Turn 3-bet verification.)*

---

### 6.4 Tournament Divergences from Conventional Wisdom (Classified by Evidence Tier)

| ID & Finding | Evidence Tier | Exact Empirical Measurements & Honest Caveats |
|---|---|---|
| **T1. Mystery Bounty / PKO Covering-Stack 100%-Range Pot/Overbet Flop Donk** | **Tier 1 (Specified Static-Bounty Utility Game, `OrcNC = 0.02%`) / Tier 2 (General Dynamic PKO)** | On `Ts 7h 4s` (`SPR = 2.25`, fixed 25-unit one-shot Mystery Bounty, Covering OOP `54BB` vs Covered IP `18BB`, pot `8BB`), conventional ChipEV wisdom checks OOP to the preflop aggressor. The **exact 49×48 Rich Continuous Oracle** completely inverts this: OOP leads **`100.0%` of its range** with **`Chk = 0.0%, 33%p = 0.0%, 50%p = 0.0%, 75%p = 0.4%, 100%p = 35.3%, 125%p = 41.3%, AI = 23.0%`** (`99.6%` in $\ge 100\%$ pot!; off-path IP behavior after `0.0%` OOP check has negligible realization probability). On this unseen OOD regime, `V16_v2_ef + v3.3 Critic` autonomously selects `OOP: Donk1.00+XR1.25` and `IP: 1S(AI)`, cutting NLockBR from `27.22%` (`Base1 V14u`) and `4.67%` (`Base1 V16_v2_ef`) to **`2.29%`** (`2.13%` with `v3.2` `IP: 1S(0.38)`). |
| **T2. Extreme Satellite Bubble Postflop-to-Preflop Coercion Feedback (`6-Left / 5-Seat`)** | **Tier 3 (Reopened Pending Clean PFVN3 Gen-3 Re-Distillation)** | On `[65, 40, 26, 22, 18, 9]` BB (`5` equal seats), `PFVN3 Gen-2` replicated Gen-1 within `0.5%` (`18BB SB` Jam `65.6%`, `40BB HJ` flat `5.5%` with `AA–TT, AK` vs `PFVN2`'s heuristic `coercion_to_oop` penalty). **Reopen Notice**: Because Gen-2 leaf harvesting erroneously passed posted street bets (`live[s]`) instead of remaining bystander stacks (`base_rem_stacks`) and randomly split augmented siblings across train/val, `T2` requires clean Gen-3 re-distillation (now fixed in `preflop_vnet.rs` & `train_preflop_v3_icm.py`) plus exact 49×48 paired verification of `[O220-C]`. |
| **T3. 6-Max FT Asymmetric Bubble (`[60,45,30,22,15,8]`, MH-ICM & FGS-1)** | **Tier 3 (Reopened Pending Clean PFVN3 Gen-3 Re-Distillation)** | `PFVN3_gen2` matched `PFVN2` within `0.1–0.2%` on 6-Max 30BB ChipEV and showed `22BB BTN` Jam (`21.1%/25.5%`) and `HJ/CO` IP flatting (`7.2%/6.7%`), but is **reopened** alongside `T2` pending clean Gen-3 re-distillation with fixed bystander-stack harvesting and exact 49×48 paired leaf verification (especially high-reach `O220-F-C` and folded-BTN SB-vs-BB leaves). |
| **T4. OOD 10-Left/8-Seat Satellite Utility-Curve × Tree-Abstraction Interaction** | **Tier 2 (`N = 1` Case Study)** | On `Kd 8h 3c` (`Unseen_10Left_8Seat_Sat`), evaluating `V16-ICM` on static trees without Villain's full `T_V^det+` defense worsened NLockBR (`B0_V16 17.94%`, `B1_V16 26.48%` vs `B1_V14 12.58%`), whereas `V16 + PDRCR002-ICM` cut NLockBR to **`8.52%`**. **Honest Oracle Cross-Check**: The Tier-1 exact 49×48 Rich Oracle actually plays `OOP: Chk 72.5%, 33%p 21.1%, 50%p 3.9%, AI 0.0%` and `IP vsChk: Chk 48.8%, 33%p 30.1%, 50%p 16.9%, AI 2.0%`. Thus `V16 + Critic`'s win came primarily from `OOP: NoDonk` (suppressing small-sample ICM over-donking) + asymmetric `T_V^det+` defense, whereas `IP: 1S(AI)` is explicitly flagged as an OOD Critic oversizing choice relative to the exact oracle's `33%/50%` bets. |

---

### 6.5 Tournament Honest Limitations & Open Engineering Work

1. **Flop-End `PDRVN016-ICM` Residual Gap vs Legacy `V15_gentle`**: While `flop_end_v16_icm_v2_ef` (`3,725` exact 49×48 samples + range-mean Huber loss) improved Layer 2B to `4.15%` (`8/8` wins vs `V14u`) and `G5 PKO` to `0.81%`, closing the remaining `G2/G3/G4` gap vs `V15_gentle` (and recovering `K=96` `G3_OOD_Sat10` `9.33%`) requires retraining `V16.1` with the newly wired `p_tie + u_tie` (`.pdrtie`) pipeline and scaling exact `K >= 64` 6-regime Flop-End datasets (`>= 8,000` samples).
2. **Preflop `PDRPFVN3-ICM` Gen-3 Re-Distillation & Bubble Reference Calibration**: With bystander-stack harvesting (`base_rem_stacks`), physical FGS seat ordering (`with_table_seat_order`), HU-with-bystanders position mapping, dead-ante side-pot settlement, and `.pdrgrp` pre-mutation source-group train/val splitting now fixed in code and unit-tested, clean Gen-3 re-distillation is required before certifying `T2`/`T3`. Additionally, the `42.5%` vs `~70–95%` 3-max Bubble `[50/30/20]` gap reflects a mismatched Push/Fold HRC comment (`50BB` BTN itself faces `BF = 1.31` while `20BB` BB receives `21.4%` pot odds to flat; the exact postflop-aware 3-max equilibrium VPIP for this specific `[50,30,20]` `[65/35]` game remains to be established by clean Gen-3 + independent exact postflop reference calibration), `2.2x` vs `2.0x` open sizing, and the now-fixed harvesting/FGS defects.
3. **`N >= 4` Non-Flat External Card-Removal Residual (`~0.3%–0.8%`)**: All 2-player and 3-player preflop trees conserve root `sum_ev == Pool` to `< 1e-12 * Pool` under exact 52-card joint private-hand measures across `Deterministic`, `AllIn2`, `AllIn3` (`Exact3WayClassTable`), and `HuFlop` (both `PDRPFVN3-ICM` and legacy `PDRPFVN1/2`); constant-baseline shift decomposition (`U = u_floor + Delta_U`) further guarantees exact `sum_ev == N * p0` and `0.0000%` NashConv for EVERY flat tournament (`N = 2..=9`, both `PDRPFVN3-ICM` and legacy `PDRPFVN1/2`), and per-leaf G6 conservation holds to `< 1e-12 * Pool` for all `N >= 2`. On `N >= 4` non-flat tables, external folded seats beyond the active 3-seat group still use factorized pairwise `m_excl` card removal on the contested surplus `Delta_U`, leaving an empirical `~0.3%–0.8%` root conservation residual (`0.28%` 5-max satellite, `0.60%` 6-max bubble); full `N`-player joint card removal for `N >= 4` remains future work.
4. **Statistical Power, Clean Retraining & Confirmatory Evaluations**: All historical withdrawn confirmatory runs remain withdrawn. The evaluation and training pipelines—unquantized Layer 4B preflop (Poker TDA Rule 43 & Rule 49-A/B `prev_highest_live` minimum raise & cumulative short all-in betting reopening + payout-independent `assert_same_action_topology`, synchronized `highest_live_bet`, short-stack & forced-blind calls, prospective-wager `<= 3` showdown contender admission synchronized across `mtt_preflop.rs` and `icm_preflop.rs`, pure `[Utility]` scale-invariant `1e-300` floors, exact `d_eff == 0` & centered flat-utility preservation plus collinear/sliver-safe `H ∩ B` clipped 2D convex-hull projection across `HuUtilityCurve`/`LeafUtilityCurve`/`PreflopFlopAvgNet`/`model_v16.py`/`mtt_preflop.rs`/G6, constant-baseline `N = 2..=9` flat exactness & flat bystander short-circuit, `N >= 4` `f64` `conv(Gamma)` `HuFlop` re-projection, scale-invariant `is_constant` 3-way showdown, exact 52-card 3-player joint private-hand measures & `Exact3WayClassTable` + exact `f64` antisymmetric `AllIn2` conserving all 2p/3p games to `< 1e-12 * Pool`, exact 3-seat `AllIn2` folded-bystander conditioning for `N >= 3`, single-seat zero-own-reach CFR across `AllIn2`/`AllIn3`/`HuFlop`) + separated communal/individual dead-ante & external dead-pot settlement (`settle_side_pots_exact`) + exact 2D-frontier `(max_ante, max_live)` bitmask FGS (`k = 1..=9`) & no-impossible-steal Case C + FGS-aligned 3-max→HU blind transition + `< 1e-12` exhaustive Flop/Turn Martingale VR, Layer 5 Common-Root Postflop Robustness Test (`HunlState::apply_action` initial-call & continuation refunds + 1-chip shove + exact joint-conditional sampler + authoritative live-precedence cross-street probes & canonical-key live read-through isolated preflop caches under deterministic budgets), full-bijection/bounds/strict-zero-reach-range-and-reach-and-utility/hull/flat-utility/FGS-1/per-seat mutation-tested `audit_mtt_leaf_g6_backup`, global cross-role Union-Find provenance + canonical order-invariant physical-board partitioning across ChipEV + Tourney/ICM, pre-hashed lock-protected streaming atomic `.pdrmanifest.json` complete-inventory binding covering `.pdreq`/`.pdreq2`/`.pdrtc2`/`.pdrtie`/`.pdrsob`/`.pdrtgrp`/`.pdrgrp` (with immutable `.pdrsob` verification during `enrich-dataset`, ChipEV `.pdrtie` verification in `train_v16_tourney.py`, and dangling-symlink/`.pdreq`/duplicate `.pdrds`/`.pdreq`/`.pdrsob` verification in `train_v4.py`) + embedded primary SHA-256 in `PDRTGRP2` & `.pdrgrp` v3 + exception-only validation (`python -O` safe), Turn `eval_max_raises = Some(2)` offline Critic labels, verified `< 1e-5` (`max 3.34e-6`) 8-case positive-SPR nonzero-`p_tie` & clipped-hull/KO-knot boundary PyTorch↔Rust parity (native SIMD & forced scalar) with `.pdrtie` `street_tag` checks, and 200BB Live Arena (action-conditioned Solver-Q leaf ranges + Independent Frozen-Pilot Split Student-$t$ `Q-AIVAT`)—have been updated and unit-tested in code; clean model retraining (`PFVN3 Gen-3`, `V16.1 + u_tie`, `Turn/Flop v3.4 Critics`) and full-scale confirmatory evaluations will proceed only after both independent reviewers explicitly sign off `GO`.
5. **No 3-Way+ Postflop Trees**: Multiway (`3-way+`) postflop ICM subgames remain explicitly out of scope.
