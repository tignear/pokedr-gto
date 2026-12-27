# pokedr-gto HUNL 200BB System & Model Card (`v14_pfv4`)

**System Name:** `pokedr-gto` (`pokedr-agent` + `pokedr-core` + `pokedr-cli`)  
**Version / Branch:** `v14_pfv4` (`feat/hunl-agent`)  
**Domain:** 2-Player Heads-Up No-Limit Texas Hold'em (HUNL), 200 BB deep, zero rake (`SB=50, BB=100, Stack=20,000`)  
**Total Model Footprint:** `6.96 MiB` (FP32) / **`3.67 MiB` (BF16, `1.90×`)** / **`2.13 MiB` (per-row INT8, `3.26×`)** across all 4 production artifacts (`~1.73M` neural parameters + `268 KiB` preflop blueprint)  

---

## 1. System Overview

`pokedr-gto` is a real-time game-theoretic (near-Nash / GTO) poker-playing and analysis system for 200 BB Heads-Up No-Limit Texas Hold'em. Rather than relying on monolithic end-to-end neural policies or heavy hand-bucketing abstractions, it combines:

1. **Exact uncompressed full-range DCFR+ subgame solving** (`NodeLocalCfrSolver`) and **exact zero-sum last-iterate preflop equilibrium solving** (Phase-1 Alternating Predictive DCFR+ + Phase-2 Pot-Scaled Optimistic Hedge / OMWU),
2. **Compact, domain-invariant neural continuation value networks** (`~0.45M–0.65M` parameters) encoding poker-specific structural invariants (exact 7-card equity, runout volatility, exact $S_4$-invariant flush/backdoor-flush/straight/backdoor-straight draw and nut-flush-blocker geometry, 52×8 card-removal blocker spectra, 2D equity–volatility dominance, smooth full-SPR Sobolev-supervised continuation heads, explicit `can_donk` conditioning, and exact box-constrained zero-sum projection), and
3. **Continual Safe Re-Solving** across Preflop, Flop, Turn, and River boundaries so the agent defends coherently even against unseen off-tree bet sizes without requiring knowledge of the opponent's private frequencies.

All runtime inference and CFR solving execute natively in Rust with zero external ML runtime dependencies, zero per-leaf heap allocations in the neural/equity hot paths, exact zero-approximation board-suit isomorphism (`S_2`/`S_3` covering `77.2%` of all Flops), and runtime-dispatched SIMD kernels (with automatic scalar fallback).

---

## 2. End-to-End Solving Architecture

```mermaid
flowchart TD
    S["Public Game State & Action History"] --> PF{"Street?"}
    PF -->|Preflop| BP["PDRPF003 v4 Blueprint<br/>(58 nodes, 0.030 bb/100 exp)"]
    BP -->|On-tree action| PF_OUT["5% Purified Action"]
    BP -->|Off-tree / custom sizing| PF_RT["Real-Time Safe Nested Preflop Solver<br/>+ PDRPFVN2 v4 Flop-Avg ValueNet<br/>(self-consistent v_alt, cached)"]
    PF_RT --> PF_OUT

    PF -->|Flop| FL["Street-Anchored Full-Range DCFR+<br/>BeforeChance(Flop) + PDRVN014 Flop-End Net<br/>(uncompressed active range, min_rel=1e-4)"]
    FL -->|Facing Flop raise, opp_reach < 25%| FL_REF["Step-2 Flop Raise Subtree Refinement<br/>(min_iters=64, hard_floor=64)"]
    FL -->|Normal / high-reach| POST_OUT["5% Purified Action"]
    FL_REF --> POST_OUT

    PF -->|Turn| TN["Exact Explicit 48-River Turn->River DCFR+<br/>(DepthLimit::None, ZERO Turn ValueNet bias)"]
    TN -->|Exports exact per-river BR-CFV| BRIDGE["TurnRiverBridge<br/>(0 neural error)"]
    TN --> POST_OUT

    PF -->|River| RV["Exact Uncompressed River DCFR+<br/>(min_rel=0.0, all legal combos)"]
    BRIDGE -->|Warm path: Bounded CFR-D min_enter=0.75| RV
    RV_SAFE["PDRVN006 River-Root Safe ValueNet<br/>(cold-cache boundary fallback)"] -.->|Cold path| RV
    RV -->|Ghost branch opp_reach < 0.5%| RV_MM["Maxmargin Safe Nested Fallback"]
    RV --> POST_OUT
    RV_MM --> POST_OUT
```

### Key Architectural Choices

| Street | Solving Method | Range Compression | Continuation / Boundary Constraint |
|---|---|---|---|
| **Preflop** | Blueprint lookup (`PDRPF003 v4`) + Real-Time Safe Nested Subgame Solving on off-tree sizes | Exact 169 canonical hand classes | Self-consistent `v_alt` evaluated by `PDRPFVN2 v4` (same model for parent baseline & child leaves; `can_donk`-aware, `0%`-reach counterfactual calibrated); dual-size Villain 3-bet belief protection |
| **Flop** | Depth-limited `BeforeChance(Flop)` DCFR+ (`alpha=1.5, gamma=3.5`) + Step-2 Flop raise refinement | **None** (`max_combos=None`, `min_rel=1e-4` dead-combo filter) | `PDRVN014` `SmoothSprSobolevNet` with exact $S_4$-invariant draw/blocker geometry & Sobolev `dV/d[ln(1+SPR)]` supervision; cached `FlopAllInMatrix`, `FlopActivePlan`, `FlopDrawTable`, and exact zero-approximation `S_2`/`S_3` suit-orbit isomorphism |
| **Turn** | **Exact explicit 48-River Turn→River DCFR+** (`DepthLimit::None`) | **None** (`max_combos=None`, `min_rel=1e-4`; cold replay capped `<=140` with bridge disabled) | Exact 48-river showdown expansion (no neural Turn ValueNet bias); exports exact `TurnRiverBridge` BR-CFVs to River |
| **River** | Exact uncompressed River DCFR+ (`<=1,024` iters) | **None** (`max_combos=None`, `min_rel=0.0` — all legal combos kept) | Warm: exact `TurnRiverBridge` Bounded CFR-D (`min_enter=0.75`); Cold: `PDRVN006` River-Root Safe ValueNet; low-reach (`<0.5%`): exact `Maxmargin` nested fallback |

---

## 3. Model Card (Production Artifact Stack)

The production stack consists of four compact binary artifacts totaling **`6.96 MiB` (FP32)**, transparently compressible via `pokedr-cli quantize-model` into self-describing **`PDRVNQ01` / `PDRPFQ02`** containers at **`3.67 MiB` (BF16, `1.90×`)** or **`2.13 MiB` (per-row symmetric INT8, `3.26×`)**:

| Component | Artifact | Format Magic | FP32 | BF16 | INT8 | Parameters / Structure | Role |
|---|---|---|---:|---:|---:|---|---|
| **Preflop Blueprint** | `preflop_200bb_pdrpf3_v4.pdrpf` | `PDRPF003` | `268 KiB` | `268 KiB` | `268 KiB` | 58 decision nodes, 8,000 PCFR+ + 4,000 exact zero-sum pot-scaled OMWU iters, **`0.030 bb/100`** fixed-leaf Nash `br_gap` | 200 BB multi-sizing preflop blueprint + stored node BR-CFVs |
| **Preflop Continuation Net** | `preflop_flop_avg_v4.pdrpfvn` | `PDRPFVN2` / `PDRPFQ02` | `1.81 MiB` | `941 KiB` | `543 KiB` | `446,071` params (`g_in=42` incl. `can_donk`+`nut78`, `[0.20, 0.88]` 16-bin equity grid, 6-basis SmoothSPR, exact `s=0`, `u16` equity table) | Exact 1,755-Flop averaged 169-class counterfactual value estimator for blueprint solving & real-time off-tree preflop defense |
| **Flop-End ValueNet** | `flop_end_v14_champ_c48_r2.pdrvn` | `PDRVN014` / `PDRVNQ01` | `2.48 MiB` | `1.26 MiB` | `700 KiB` | `~651K` params (`g_in=57, c_in=24, g_h=256×3, ctx=160, c_h=48, 2×16 bins, 4h, 2 rounds`) | Depth-limited Flop continuation leaf evaluator (`SmoothSprSobolevNet` + exact draw/blocker geometry) |
| **River-Root Safe ValueNet** | `river_v6_r2_100k_c48.pdrvn` | `PDRVN006` / `PDRVNQ01` | `2.41 MiB` | `1.22 MiB` | `675 KiB` | `~631K` params (`g_in=52, c_in=16, g_h=256×3, ctx=160, c_h=48, 32 bins, 4h, 2 rounds`) | River-root Safe Re-Solving `v_alt` fallback when `TurnRiverBridge` is unavailable |
| **Total Production Stack** | — | — | **`6.96 MiB`** | **`3.67 MiB`** | **`2.13 MiB`** | `~1.73M` neural params + blueprint (`1.97×` BF16 / `3.41×–3.65×` INT8 on neural nets) | Transparent auto-decode at load time |

> **Offline Distillation Teacher (not loaded at runtime):** `flop_root_v14_c64_r2.pdrvn` (`PDRVN014`, `street_tag=30`, `~754K` params, `2.88 MiB`) is an uncompressed 5-stratum Flop-Root ValueNet trained on 36,000 samples (5BP solved via exact 49×48 `DepthLimit::None`; 4BP/3BP/SRP/Limp solved via `V14-Champ179k`; 50/50 independent `can_donk`). It supplies the exact 1,755-canonical-Flop integral targets (`PDRPFDS2`, 37,500 samples: 22,500 non-BP foundation + 15,000 1-round ReBeL bootstrap) used to train `preflop_flop_avg_v4.pdrpfvn`.
>
> **Why no Turn ValueNet?** Ablations against exact ground-truth solvers demonstrated that solving the Turn→River subtree explicitly across all 48 rivers (`DepthLimit::None`) with full uncompressed active ranges eliminates continuation approximation bias on Turn check-raises/overbets AND supplies zero-neural-error cross-street BR-CFVs (`TurnRiverBridge`) directly into River Safe Re-Solving.

### Key Inductive Biases (`PDRVN014` & `PDRPFVN2`)

1. **`PDRVN014` Flop Continuation (`SmoothSprSobolevNet` + Exact Draw/Blocker Geometry):**
   - Computes exact 1,176-runout 7-card showdown equity, exact 49-turn 6-card equity (`eq6`), `eq6 - eq7` draw-realization gap, and exact deterministic, suit-invariant 49-turn equity volatility (`vol`) and nut probability (`nut_prob`).
   - Precomputes a cached board-level `FlopDrawTable` providing 7 exact $S_4$-invariant combo draw/blocker indicators (`has_fd`, `has_bdfd`, `has_sd8`, `has_sd4`, `has_bdsd`, `has_nut_flush_blocker`, `eq6 - eq`) and 4 opponent draw-density aggregates (`Gate 3 exact_L1 = xproc_L1 = 0.000000`).
   - Uses 52×8 card-removal blocker spectra, 2-round polarity-aware dominance attention on a `2×16` (`equity × volatility`) grid, full-SPR `C^1` Sobolev supervision (`dV/d[ln(1+SPR)]`), and implicit exact `[0, 1 + SPR]` box-constrained zero-sum projection.
2. **`PDRPFVN2` Exact 1,755-Flop Preflop Continuation Net:**
   - Adds explicit `can_donk` conditioning and top-tail range-nut features (`sb_nut78`, `bb_nut78`, `g_in=42`), tightened `[0.20, 0.88]` 16-bin equity pooling with empty-bin smoothing (eliminating `0%`-reach premium OOD collapse), antisymmetric strategy transfer, and a 6-basis SmoothSPR head (`anchors = [0.3, 1.0, 3.0, 10.0, 30.0]`) with exact `0.000e0` boundary error at `SPR = 0` and exact `f64` bisection zero-sum box projection.
   - Trained with mild 200 BB Neyman pot weighting `(pot_bb / 18)^0.35` clamped to `[0.65, 2.2]` and `6×` zero-reach premium counterfactual supervision.
3. **Exact Zero-Sum Last-Iterate Preflop Solver (`PCFR+` → Pot-Scaled `OMWU`):**
   - Neural range-dependent continuation leaves $V_{\text{leaf}}(r_{SB}, r_{BB})$ are non-bilinear, leaving a Jensen gap in time-averaged CFR iterates. Warm-starting a cosine-decayed, pot-normalized exact zero-sum Optimistic Hedge (`OMWU`) polish from the Alternating `PCFR+` average converges the last iterate directly to the fixed point, cutting root Nash `br_gap` **`23×`** (`0.688 → 0.030 bb/100`, all 11 major nodes `<= 0.0184 BB`).

---

## 4. Game-Theoretic Integrity & Stability Mechanisms

- **Public-Only Subgame Construction:** Subgame ranges depend strictly on public state and public belief (never injecting Hero's private hole cards into range selection), preventing private-information leakage.
- **Deterministic Multi-Threaded CFR Reduction:** Parallel `NodeLocalKind::Chance` traversals write to indexed buffers and accumulate in canonical index order, eliminating floating-point thread-order non-determinism.
- **Board-Suit Automorphism Preservation & Exact Flop Suit Isomorphism:** `BeliefState::to_range_spec` canonicalizes verified board-suit orbits (`exact_L1 = xproc_L1 = 0.000000` across River, Two-Tone Flop, and Monotone Flop). On symmetric Flops (`77.2%` of all boards), both exact 49-turn equity sweeps (`FlopIsoPlan`) and neural leaf evaluations (`LeafOrbitPlan`) dynamically verify invariance along minimal group generators and deduplicate canonical orbits with zero approximation error.
- **Exact Executed-Policy Belief Ledger & Low-Reach Stability:** Hero's belief updates track the exact executed purified policy per street; `NodeLocalCfrSolver` applies a reach floor (`eff_r = max(own_reach, 1e-6 * root_weight)`) during `strategy_sum` accumulation to eliminate low-reach oscillation.
- **Action Purification (5% Threshold):** Both Preflop and Postflop action sampling prune `<5%` solver tail noise (preserving single argmax fallback when needed).
- **Self-Consistent Preflop `v_alt` & Dual-Size Villain 3-Bet Belief Protection:** Off-tree real-time preflop safe re-solving evaluates both parent baseline `v_alt` and child leaves with the exact same loaded `PDRPFVN2 v4` network, eliminating cross-model gadget bias.

---

## 5. Objective Evaluation & Benchmark Results

All benchmarks below evaluate the promoted `v14_pfv4` production stack with **zero opponent-specific tuning** and **zero heuristic preflop frequency overrides**.

### 5.1 Upstream Preflop & Continuation Pipeline Verification (Stages A / B / C)

| Stage & Metric | Prior Baseline (`V11` / `PFv2` / `v3`) | **`v14_pfv4` Promoted Stack** | Gate / Target |
|---|---:|---:|---:|
| **Stage A (`Flop-Root V14`, 192 unseen flops)** `max \|dCD_err\|` | `0.221p` (`can_donk` cliff) | **`0.0067p`** | `< 0.015p` |
| **Stage A** mean `\|bias\|` across 58 `(regime, anchor, pos)` cells | `> 0.030p` (5BP `AA -0.0455p`, 4BP `A5s -0.0506p`) | **`0.0055p`** (5BP `AA -0.0107p`, 4BP `A5s -0.0077p`) | `< 0.015p` |
| **Stage B (`PDRPFVN2 v4`, 3,000 held-out 1,755-Flop)** `V_MAE` / `P90` | — | **`0.00230p`** / **`0.00536p`** | `< 0.008p` |
| **Stage B** max `\|bias\|` across all 5 SPR strata × 6 anchors | — | **`0.0025p`** (`5BP 0.0003p, 4BP 0.0010p, 3BP 0.0015p, SRP 0.0025p, Limp 0.0023p`) | `< 0.015p` |
| **Stage B** `0%`-reach counterfactual `zAA` MAE | collapsed (`-4.35` to `-5.46 BB`) | **`0.0122p`** (`AA_mae = 0.0056p`, bias `-0.0008p`) | `< 0.015p` |
| **Stage C (`PreflopBlueprint v4`)** Root Fixed-Leaf Nash `br_gap` | `0.6875 bb/100` | **`0.030 bb/100`** (`23×` reduction; `sb_ev = +15.81 bb/100`) | `< 0.15 bb/100` |
| **Stage C** Max Conditional Node BR Gap (11 major nodes) | — | **`0.0184 BB`** (`10/11 <= 0.0066 BB`) | `< 0.05 BB` |
| **Stage C** Direct 1,755-Flop `V14` vs `PDRPFVN2` Alignment | `4BP BB AA -4.35 BB`, `5BP SB AA -5.46 BB` | **`4BP BB AA +0.47 BB`, `5BP SB AA +0.17 BB`** (`32×` tighter; `SRP 0.016/0.031 BB`, `3BP 0.089/0.056 BB`) | `< 0.015p` |

- **Emergent 200 BB Zero-Rake GTO Ranges (`v3 → v4`, zero manual edits):** `b225` `22–77` flatting (`22: 0%→36%` … `77: 0%→16%`), `b225b900b2250` 4BP traps (`KK: 0%→19%`, `QQ: 46%→67%`, `JJ: 82%→94%`, `AKs: 12%→50%`, `AKo: 8%→20%`, `72o: c 10%→f 100%`), and continuous 5-bet monotonicity (`88` fold rate vs `b4500..b12000` monotonically rises `0% → 0% → 4% → 19% → 36% → 68%`, eliminating `v3`'s `99%` call spew vs `b12000`).

### 5.2 Flop-End Continuation ValueNet Progression (`sob_val_300` & 16-Spot Exact 49×48 Flop-to-River Oracle)

| Model | `sob_val_300` `V_MAE` | `sob_val_300` `EV_MAE` | Sobolev `dV/d[ln(1+s)]` `r` / `Sign(\|dV\|>=2e-3)` | 16-Spot Oracle `AvgEVL` | 16-Spot `vsCBL` | 16-Spot `AvgTV` |
|---|---:|---:|---:|---:|---:|---:|
| `PDRVN010` (`v12_final`) | `0.02232` | — | — | — | — | — |
| `PDRVN013-Champ179k` (`v13`) | `0.01665` | `0.00310` | `0.9807` / `86.5%` | `3.55` | `4.17` | `0.140` |
| **`PDRVN014-Champ179k` (`v14`)** | **`0.01404` (`-15.7%`)** | **`0.00287` (`-7.4%`)** | **`0.9826` / `91.2%`** | **`2.80` (`-21.1%`)** | **`2.43` (`-41.7%`)** | **`0.120`** |

### 5.3 Independent Third-Party Exact Solver (`b-inary/postflop-solver`, Zero Variance, Fixed Iters `96/64/768`)

Evaluated against an unmodified third-party PioSOLVER-grade Rust exact solver (`b-inary/postflop-solver`) across the canonical 10-spot (`core10`) and expanded 20-spot (`ext20`) suites:

| Suite & Evaluation Condition | `v13` + `v3/PFv2` | `v14` + `v3/PFv2` | **`v14` + `v4/PFv4`** | Change (`v4` vs `v3` on `v14`) |
|---|---:|---:|---:|---:|
| **`ext20` All 20 Spots — Mean `NLockBR`** | `+252.6 mBB` | `+280.8 mBB` | **`+238.4 mBB`** | **`-15.1%` (all-time best)** |
| `ext20` `riv_4bp_vs_75p` `NLockBR` | `+1,667 mBB` | `+2,408 mBB` | **`+1,544.7 mBB`** | **`-35.9%`** |
| `ext20` `turn_4bp_vs_67p` `NLockBR` | — | `+1,138 mBB` | **`+1,048.1 mBB`** | **`-7.9%`** |
| `ext20` `flop_4bp_2tone_33p` `NLockBR` | — | `+437 mBB` | **`+350.5 mBB`** | **`-19.8%`** |
| `ext20` Flop 5 Spots — Sum `NLockBR` | `+893.2 mBB` | `+824.9 mBB` | **`+795.3 mBB`** | **`-3.6%` (all-time best)** |
| **`core10` Exact Oracle Ranges — Mean `NLockBR`** | `+45.5 mBB` | **`+38.3 mBB`** | **`+38.3 mBB`** | unchanged (`V14` Flop-End) |
| **`core10` Own Ranges — Mean `NLockBR`** | `+66.9 mBB` | `+59.3 mBB` | `+63.3 mBB` | `+4.0 mBB` *(see note)* |

> **Honest `core10` Own-Range Note:** The `+4.0 mBB` own-range shift on `core10` (`+59.3 → +63.3 mBB`) is driven by a single spot (`flop_3bp_vs_75p = +204.3 mBB`) where `bench_pokedr` hardcodes a tight static `16%` `TBP_OOP` benchmark range, whereas `v4`'s `{3x, 4x}` 3-bet sizing tree 3-bets `22.6%` in equilibrium. Under matched exact oracle ranges (`core10` Exact), `NLockBR` remains `+38.3 mBB`, and across the broader 20-spot `ext20` suite (including all three 4BP spots), `v4` sets a new all-time best of `+238.4 mBB`.

### 5.4 Variance-Reduced Local Best Response (`Plan-B RB-v2(t=4)`, Lisý & Bowling 2017)

Evaluated with mathematically unbiased **Rao-Blackwellized Multi-Runout LBR** (`LbrEstimator::RaoBlackwell`, `turn_runouts=4`, deterministic `--fixed-iters 48,32,384`) across both full 4-street and postflop-only modes:

| LBR Mode & Scope | `v14` + `v3/PFv2` | **`v14` + `v4/PFv4`** | `Δ(v4 − v3)` | Key Breakdown |
|---|---:|---:|---:|---|
| **Full 4-Street `Fcpa` (400h, `s70001..s70004`)**<br/>*Directly attacks Preflop (`3.5x/5x 3B, 2.5x 4B/5B, All-In`) + Postflop* | `-86.72 ± 104.41 BB/100` | **`-173.36 ± 128.86 BB/100`** | **`-86.64 BB/100`** (`4/4` seeds lower) | **`End=Preflop`: `+8,643` (`+21.61 BB/100`) → `-23,513` (`-58.78 BB/100`), `-32,155` chips (`-80.39 BB/100`, `4/4` seeds)** |
| **Postflop `MultiSize` (800h, `s60001..s60008`)**<br/>*Replays Hero's own preflop blueprint; attacks postflop `0.25p..4p+AllIn`* | `+4.46 ± 39.72 BB/100` | `+18.18 ± 42.33 BB/100` | `+13.72 ± 58.05 BB/100` (`z=+0.46`, flat) | Per-seed `v4`: `+4.0, +32.2, +115.1, +81.7, -35.3, -39.5, -50.8, +38.0` vs `v3`: `-31.8, -54.9, -42.1, +65.7, +8.6, +95.7, -16.6, +11.1` |

*(Negative LBR winrate means the omniscient-range LBR attacker loses chips to the agent. Note that `MultiSize` replays Hero's preflop blueprint rather than attacking preflop, so changing the blueprint alters postflop hand distributions and decouples CRN correlation across pairs; across 800h the difference is statistically indistinguishable from zero.)*

### 5.5 Live Duplicate Head-to-Head (`v14_pfv4` vs `v14_champ`, 6,000 Hands)

6,000-hand live `--mode match` duplicate match (`3,000` mirrored deal pairs across 4 independent seeds `s91001..s91004`), identical postflop stack (`V14-Champ179k` + exact Turn + `River V6`), changing only Preflop Blueprint & Preflop Continuation Net (`v4/PFv4` vs `v3/PFv2`):

| Metric | Value (`n = 6,000` hands / `3,000` duplicate pairs) |
|---|---:|
| **Paired Duplicate Raw** | **`+34.30 ± 29.91 BB/100`** (`+343.0 mBB/hand`, `+205,785` chips, **`z = +2.25`, `p = 0.024` two-sided**, **4/4 seeds positive**: `+48.6, +29.5, +49.0, +10.2`) |
| **All-In EV / True AIVAT** | **`+30.28` / `+29.90 BB/100`** (`+181,694` / `+179,407` chips) |
| **By Seat** | `SB (IP) = +25.44 BB/100 (+76,332)` \| `BB (OOP) = +43.15 BB/100 (+129,453)` |
| **By Preflop Pot Type (full breakdown)** | `3BP_post (n=423): +111,441 (+263.45 BB/100)` \| `4BP_post (n=58): +36,145 (+623.19 BB/100)` \| `SRP_post (n=2,416): +61,841 (+25.60 BB/100)` \| `Limp(ck) (n=355): +10,000 (+28.17 BB/100)` \| `Limp_iso (n=273): -8,310 (-30.4 ± 128.4 BB/100)` |
| **Live Decision Latency** | Identical to baseline (`preflop 0.9 ms`, `flop 807 ms`, `turn 674 ms`, `river 301 ms`) |

*(Prior step reference: `V14-Champ179k` vs `V13-Champ179k` 6,000h duplicate H2H achieved `+36.70 ± 37.40 BB/100` Raw / `+29.10 ± 36.13` All-In EV; historical 8,000h public Slumbot reference on `v12_final` achieved `+32.74 ± 36.89 BB/100` Raw / `+28.75 ± 34.74` True AIVAT.)*

### 5.6 Automated Verification & Regression Audit Suite

- **Release Unit Test Suite:** Full workspace `cargo test --release` passes with **0 failures and 0 warnings**, covering exact $S_4$ draw-table invariance, `PDRVN014` & `PDRPFVN2` Rust↔PyTorch parity, `PDRVNQ01` / `PDRPFQ01` / `PDRPFQ02` BF16 & INT8 quantization round-trips, exact zero-sum box projection, and Plan-B LBR unbiasedness tests.
- **Automated 4-Gate End-to-End Audit Suite (`scripts/audit_suite.py`):** Deterministically verifies (1) Preflop continuous 3-bet/4-bet/5-bet OOD & monotonicity sweeps (including `88` folding `>=40%` and monotonically vs large 5-bets up to `b12000`), (2) River `0.25p–4.0p` MDF monotonicity & nut-defense floor, (3) Within-tree and cross-process suit symmetry & private-information non-leakage (**`exact_L1 = xproc_L1 = 0.000000`** on River 4-flush, Two-Tone Flop, and Monotone Flop), and (4) 8 historic catastrophe & convergence-floor checks (`>= 64` iters, `< 5%` forbidden spew; `p211a`/`p211b` on `6hQsQd` calibrated against exact 49×48 `b-inary` GTO using `v4`'s actual `b225c` ranges, guarding pure no-draw air `7c2c`/`8c2c` [`100.0%` exact Fold] rather than the `0.00/+0.12`-chip BDFD+BDSD bluff boundary hands `5c3c`/`4c3c`). **ALL 4 GATES PASS (0 violations).**

---

## 6. Usage

Build the release binary and start the JSON-lines stdio agent:

```bash
cargo build --release --bin pokedr-cli

# Optional: convert FP32 ValueNets to compact BF16 (3.67 MiB total) or per-row INT8 (2.13 MiB total)
./target/release/pokedr-cli quantize-model \
  --input <models>/preflop_flop_avg_v4.pdrpfvn \
  --output <models>/preflop_flop_avg_v4.int8.pdrpfq \
  --codec int8

# Start the JSON-lines stdio agent (loads FP32, BF16, or INT8 artifacts transparently)
./target/release/pokedr-cli agent-stdio \
  --mode match \
  --seed 42 \
  --preflop-bp <models>/preflop_200bb_pdrpf3_v4.pdrpf \
  --preflop-vnet <models>/preflop_flop_avg_v4.pdrpfvn \
  --flop-vnet <models>/flop_end_v14_champ_c48_r2.pdrvn \
  --safe-river-vnet <models>/river_v6_r2_100k_c48.pdrvn

# Run variance-reduced Plan-B LBR (fcpa for 4-street preflop+postflop, or multisize for postflop)
./target/release/pokedr-cli eval-lbr \
  --mode match --lbr-mode fcpa --lbr-estimator rb --turn-runouts 4 \
  --fixed-iters 48,32,384 --pairs 50 --seed 70001 \
  --preflop-bp <models>/preflop_200bb_pdrpf3_v4.pdrpf \
  --preflop-vnet <models>/preflop_flop_avg_v4.pdrpfvn \
  --flop-vnet <models>/flop_end_v14_champ_c48_r2.pdrvn \
  --safe-river-vnet <models>/river_v6_r2_100k_c48.pdrvn

# Run automated 4-gate deterministic audit suite
python3 scripts/audit_suite.py
```

> **Note:** Omit `--turn-vnet` and `--safe-turn-vnet` so the agent runs the exact 48-river explicit Turn→River solver and feeds zero-neural-error `TurnRiverBridge` constraints into River solving.

---

## 7. Known Limitations, Risks & Responsible Use

1. **Zero-Rake 200 BB HUNL Scope (Including Small-Sizing 4B/5B Pocket-Pair Defense):** Calibrated exclusively for **2-player 200 BB HUNL with zero rake**. Shallow stacks (`<50 BB`), deep stacks (`>300 BB`), raked structures, and multi-way pots are outside the trained/solved specification. In particular, low pocket pairs (`22–77`) calling tiny `2.5x` 4-bets (`22.5 BB`, `30%` pot odds, `SPR=3.94`) or `2.3x` 5-bets (`51.75 BB`, `28.3%` odds, `SPR=1.43`) is verified via direct 1,755-Flop `Flop-Root V14` integration to be genuinely `+1.87 to +5.54 BB` `+EV` over folding under **zero rake**, but can become `-EV` in raked cash games.
2. **Postflop ValueNet Distribution Shift Opportunity:** While the entire upstream preflop pipeline (`Flop-Root V14` → `PDRPFVN2 v4` → `PreflopBlueprint v4`) has been rebuilt and validated, the runtime postflop `Flop-End V14` (`flop_end_v14_champ_c48_r2.pdrvn`) and `River V6` (`river_v6_r2_100k_c48.pdrvn`) networks were trained on pre-`v4` PBS distributions (prior to emergent `22–77` flatting and `KK/QQ/AKs` 4BP calling traps). Retraining postflop continuation ValueNets on `v4` self-play PBS distributions is the primary next improvement lever.
3. **Cold Off-Tree Preflop Solve Latency:** `PDRPFVN2 v4` (`446K` params) takes `~948 µs/leaf` single-threaded (amortized across multi-threaded batching); repeated off-tree queries are cached (`< 0.01 ms`, and live 6,000h average preflop latency is `0.9 ms`), but the very first cold solve of an unseen off-tree preflop bet size on low-core environments can take several hundred milliseconds.
4. **Wall-Clock Iteration Depth:** Match mode operates under wall-clock decision budgets (`flop=450ms, turn=400ms, river=300ms`) with minimum iteration floors (`>=32` Flop/Turn, `>=64` Flop raise refinement & River). Slower environments complete fewer iterations per wall-clock budget; deterministic audits should set `--fixed-iters` / `POKEDR_AUDIT_FIXED_ITERS`.
5. **GTO vs Exploitative Play:** The agent is designed for low exploitability (near-Nash defense), not adaptive opponent modeling; against weak or severely imbalanced opponents, a dedicated exploitative agent can achieve higher winrates at the cost of higher exploitability.
6. **Ethical & Fair-Play Notice:** This software is intended strictly for **game-theory research, AI benchmarking, and offline post-hand study**. Using real-time solver assistance (RTA) in live online poker games violates platform terms of service and fair-play standards and is explicitly discouraged.
