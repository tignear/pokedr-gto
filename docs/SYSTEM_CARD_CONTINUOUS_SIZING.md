# System Card: Continuous Bet-Size Optimization for 200BB HUNL & 6-Max MTT (ICM/FGS/PKO)

**Status**: 200BB HUNL Continuous Sizing Verified (`v17_cont` + Split Critics `PDRCR002`/`PDRCR001`); Tournament (`PDRVN016-ICM` + `PDRPFVN3-ICM` + `PDRCR002-ICM`) section appended upon completion of 5-Layer + OOD-ICM (`G1–G7`) verification.  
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
   - Whenever Hero's candidate includes a small bet $\le 0.35P$, Villain's large counter-raises (`{1.50P, 2.50P, AllIn}` on Flop; `{1.25P, AllIn}` on Turn) are probed and any profitable deterrent is added monotonically to $T_V^{\text{det}+}$, preventing `0.25p -> 4x XR` LBR collapse.
3. **Distilled Two-Tower Candidate-Scoring Critic ($Q_\theta(s, T_H)$, `PDRCR002`)**:
   - Online Mode B scouting costs `~105–375ms` per street root, starving Pass 2 CFR iterations under live budgets. We distill Mode B + contrastive reference menus into a Two-Tower Candidate-Scoring Critic scoring every candidate in **`1.1–3.9ms`** (`~97x` faster), returning almost the entire budget to Pass 2 DCFR+.
   - `PDRCR002` encodes a `122`-dim strictly public, suit-canonicalized, pot-scale-invariant, independently affine-invariant state representation (range/equity/joint $4\times 4$ matrix, SPR, geometric size $b_{\text{geo}}$, capped-rake kink $b_{\text{kink}}$, 10-dim board texture + role-ordered flush-draw geometry, and 33-dim unified `HuUtilityCurve` features) paired with `24`-dim candidate plan features.
   - Trained with EV-temperature listwise KL loss ($\tau = 2.5\text{ mPot}$) + within-spot relative Huber loss (immune to multimodal mean-collapse).
4. **Live Re-Solving & MDF Snap-Replace Integrity (Fixes A1–A5)**:
   - Observed off-grid live bets/raises by either player use exact MDF Snap-Replace (`0.25` log-ratio threshold on raises, matched `min_reach = 0.015` fallback) so forced action histories never inject low-reach ghost twin branches.
   - Exact $S_4$ suit canonicalization guarantees `0.000000` cross-process suit-permutation invariance and zero private-hand leakage (`hero_hand = None` in all planning/feature extractors).
   - Safe Nested Re-Solving protects River subgames via `TurnRiverBridge` (see Section 5 for Turn-root coverage limitations).
5. **Calibrated Gen-2 Continuous ValueNets (`v17_cont`) & Closed-Loop Preflop (`PFv5b`)**:
   - Warm-started from universal ChipEV `V14u` (`PDRVN014`) with balanced full-range replay (`160k+` Flop-End / `43k+` Flop-Root) + `K=96/112` Critic-generated continuous trees + exact 49×48 anchors, passing our `|bias| < 3.0 mPot` EQR Calibration Gate before generating 1,755-Flop-integrated preflop targets (`PFv5b`).

---

## 2. Non-Circular Evaluation Summary (200BB HUNL)

### 2.1 Postflop Continuous Sizing: Unified Exact Full-Tree Benchmarks (Zero ValueNet in Evaluator)

All benchmarks below evaluate every method under **strictly equal wall-clock budgets** against exact full-tree minimax / exploitability oracles (zero neural approximation in the judge):

#### A. Flop Unified 49×48 Rich Continuous Oracle (`7` ChipEV archetypes, equal `650ms` budget, `max_combos=48`)

| Method | Mean Loss (% Pot) | vs `Base1` | Max Worst-Spot Loss | Avg Scout Time | Avg Pass 2 Iters |
|---|---:|---:|---:|---:|---:|
| `Base0` (Single 50% static) | 34.89% | +33.0% | 49.49% | 0.0 ms | — |
| `Base1` (Static 33%/75% grid) | 26.24% | 0.0% | 37.42% | 0.0 ms | 164.0 |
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

1. **Statistical Power of Live Match & LBR Tests**: The 1,200-hand live duplicate H2H match (`+41.96 ± 73.54` Raw / `+23.31 ± 71.63` AIVAT) and 90-hand MultiSize LBR (`-5.25 ± 91.86`) have 95% CIs that include zero. Establishing `p < 0.05` live H2H superiority against static baselines requires `~10,000+` duplicate hands (or stronger variance reduction than current AIVAT's `2.6%` CI shrinkage).
2. **SafeGadget Coverage Gap on Turn Street Roots**: In the 1,200-hand live match (`eligible=2,053`), **`1,216` (`59.2%`) Turn street roots were `unconfigured`** (no Flop→Turn safe subgame constraint); only River subgames (`active=837`, `failed=0`) currently receive `TurnRiverBridge` safe nested re-solving. Implementing a Flop→Turn safe bridge remains open engineering work.
3. **Legacy Turn Critic (`plan_critic_v3.pdrcr1`) Format Caveat**: The 200BB Champion Turn Critic still uses `PDRCR001`, whose `feat[83] = ln(pot/1000)/4` is not strictly pot-scale invariant (potentially OOD on very large `15,000+` chip pots) and predates the A1/B1 `+V` counter-check label updates. Retraining Turn on unified `PDRCR002` (completed in the Tournament `PDRCR002-ICM` pipeline below) resolves this.
4. **Champion Deployment Mismatch**: The 1,200-hand live H2H and 90-hand LBR runs evaluated static-trained `V15_gentle` rather than newly calibrated Gen-2 `flop_end_v17_cont_c48_r2`; end-to-end live H2H verification of `v17_cont` remains future work.
5. **Turn Root Raise Depth & Low-SPR Convergence**: Live Turn planning caps Turn street roots at `max_raises = 1` (preventing proactive Turn 3-bet tree planning), and low-SPR 3BP check-raise defense spots (e.g., `9sQhTh`, `SPR=0.98`) remain sensitive to live iteration budgets (`KsQd` jam `13.3%` at `it=128` vs `45–55%` at `it=256`).
6. **Residual Deep-SPR Neural Smoothing**: `flop_root_v17_cont` exhibits `58.38 mPot` MAE and `+4.73 / -6.08 mPot` residual signed bias on deep-SPR held-out continuous trees (`holdout_cont_root_64_k96`, `N=64`), explaining the spurious `AA` EV drop in `PFv5b`.
7. **No 3-Way+ Postflop Support**: Postflop optimization and `HuUtilityCurve` strictly assume heads-up continuation trees.

---

## 6. Tournament Extension: 6-Max MTT + ICM / FGS / Satellite / PKO + Continuous Sizing

*(To be populated upon completion of `PDRVN016-ICM`, `PDRCR002-ICM`, and `PDRPFVN3-ICM` training, full 5-Layer `eval-tourney`, and Layer 6 OOD-ICM Falsification Gates `G1–G7`.)*
