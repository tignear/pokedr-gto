# pokedr-gto HUNL 200BB System & Model Card (`v14_champ`)

**System Name:** `pokedr-gto` (`pokedr-agent` + `pokedr-core` + `pokedr-cli`)  
**Version / Branch:** `v14_champ` (`feat/hunl-agent`)  
**Domain:** 2-Player Heads-Up No-Limit Texas Hold'em (HUNL), 200 BB deep, zero rake (`SB=50, BB=100, Stack=20,000`)  
**Total Model Footprint:** `6.08 MiB` (FP32) / **`3.21 MiB` (BF16, `1.89×`)** / **`1.89 MiB` (per-row INT8, `3.21×`)** across all artifacts (`~1.52M` neural parameters + `268 KiB` preflop blueprint)  

---

## 1. System Overview

`pokedr-gto` is a real-time game-theoretic (near-Nash / GTO) poker-playing and analysis system for 200 BB Heads-Up No-Limit Texas Hold'em. Rather than relying on monolithic end-to-end neural policies or heavy hand-bucketing abstractions, it combines:

1. **Exact uncompressed full-range DCFR+ subgame solving** (`NodeLocalCfrSolver`),
2. **Compact, domain-invariant neural continuation value networks** (`~0.24M–0.65M` parameters) encoding poker-specific structural invariants (exact 7-card equity, runout volatility, exact $S_4$-invariant flush/backdoor-flush/straight/backdoor-straight draw and nut-flush-blocker geometry, 52×8 card-removal blocker spectra, 2D equity–volatility dominance, smooth full-SPR Sobolev-supervised continuation heads, and exact box-constrained zero-sum projection), and
3. **Continual Safe Re-Solving** across Preflop, Flop, Turn, and River boundaries so the agent defends coherently even against unseen off-tree bet sizes without requiring knowledge of the opponent's private frequencies.

All runtime inference and CFR solving execute natively in Rust with zero external ML runtime dependencies, zero per-leaf heap allocations in the neural/equity hot paths, exact zero-approximation board-suit isomorphism (`S_2`/`S_3` covering `77.2%` of all Flops), and runtime-dispatched x86-64 SIMD kernels (AVX-512F / AVX-512 BF16 / AVX2+FMA with scalar fallback).

---

## 2. End-to-End Solving Architecture

```mermaid
flowchart TD
    S["Public Game State & Action History"] --> PF{"Street?"}
    PF -->|Preflop| BP["PDRPF003 Blueprint<br/>(58 nodes, 0.69 bb/100 exp)"]
    BP -->|On-tree action| PF_OUT["5% Purified Action"]
    BP -->|Off-tree / custom sizing| PF_RT["Real-Time Safe Nested Preflop Solver<br/>+ PDRPFVN1 Flop-Avg ValueNet<br/>(self-consistent v_alt, cached)"]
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
| **Preflop** | Blueprint lookup (`PDRPF003`) + Real-Time Safe Nested Subgame Solving on off-tree sizes | Exact 169 canonical hand classes | Self-consistent `v_alt` evaluated by `PDRPFVN1` (same model for parent baseline & child leaves); dual-size Villain 3-bet belief protection |
| **Flop** | Depth-limited `BeforeChance(Flop)` DCFR+ (`alpha=1.5, gamma=3.5`) + Step-2 Flop raise refinement | **None** (`max_combos=None`, `min_rel=1e-4` dead-combo filter) | `PDRVN014` `SmoothSprSobolevNet` with exact $S_4$-invariant draw/blocker geometry & Sobolev `dV/d[ln(1+SPR)]` supervision; cached `FlopAllInMatrix`, `FlopActivePlan`, `FlopDrawTable`, and exact zero-approximation `S_2`/`S_3` suit-orbit isomorphism |
| **Turn** | **Exact explicit 48-River Turn→River DCFR+** (`DepthLimit::None`) | **None** (`max_combos=None`, `min_rel=1e-4`; cold replay capped `<=140` with bridge disabled) | Exact 48-river showdown expansion (no neural Turn ValueNet bias); exports exact `TurnRiverBridge` BR-CFVs to River |
| **River** | Exact uncompressed River DCFR+ (`<=1,024` iters) | **None** (`max_combos=None`, `min_rel=0.0` — all legal combos kept) | Warm: exact `TurnRiverBridge` Bounded CFR-D (`min_enter=0.75`); Cold: `PDRVN006` River-Root Safe ValueNet; low-reach (`<0.5%`): exact `Maxmargin` nested fallback |

---

## 3. Model Card (Production Artifact Stack)

The production stack consists of four compact binary artifacts totaling **`6.08 MiB` (FP32)**, transparently compressible via `pokedr-cli quantize-model` into self-describing **`PDRVNQ01` / `PDRPFQ01`** containers at **`3.21 MiB` (BF16, `1.89×`)** or **`1.89 MiB` (per-row symmetric INT8, `3.21×`)**:

| Component | Artifact | Format Magic | FP32 | BF16 | INT8 | Parameters / Structure | Role |
|---|---|---|---:|---:|---:|---|---|
| **Preflop Blueprint** | `preflop_200bb_pdrpf3_v3.pdrpf` | `PDRPF003` | `268 KiB` | `268 KiB` | `268 KiB` | 58 decision nodes, 2,500 DCFR+ iters, `0.6875 bb/100` fixed-leaf exp | 200 BB multi-sizing preflop blueprint + stored node BR-CFVs |
| **Preflop Continuation Net** | `preflop_flop_avg_v2.pdrpfvn` | `PDRPFVN1` / `PDRPFQ01` | `919 KiB` | `469 KiB` | `293 KiB` | `~235K` params (`hidden=128, d_hand=64, tokens=16, heads=4, buckets=16`; `u16` exact equity table) | Flop-averaged 169-class counterfactual value estimator for real-time off-tree preflop solving |
| **Flop-End ValueNet** | `flop_end_v14_champ_c48_r2.pdrvn` | `PDRVN014` / `PDRVNQ01` | `2.48 MiB` | `1.26 MiB` | `700 KiB` | `~651K` params (`g_in=57, c_in=24, g_h=256×3, ctx=160, c_h=48, 2×16 bins, 4h, 2 rounds`) | Depth-limited Flop continuation leaf evaluator (`SmoothSprSobolevNet` + exact draw/blocker geometry) |
| **River-Root Safe ValueNet** | `river_v6_r2_100k_c48.pdrvn` | `PDRVN006` / `PDRVNQ01` | `2.41 MiB` | `1.22 MiB` | `675 KiB` | `~631K` params (`g_in=52, c_in=16, g_h=256×3, ctx=160, c_h=48, 32 bins, 4h, 2 rounds`) | River-root Safe Re-Solving `v_alt` fallback when `TurnRiverBridge` is unavailable |
| **Total Production Stack** | — | — | **`6.08 MiB`** | **`3.21 MiB`** | **`1.89 MiB`** | `~1.52M` neural params + blueprint (`1.97×` BF16 / `3.63×` INT8 on `PDRVN014`) | Transparent auto-decode at load time |

> **Why no Turn ValueNet?** Ablations against exact ground-truth solvers demonstrated that solving the Turn→River subtree explicitly across all 48 rivers (`DepthLimit::None`) with full uncompressed active ranges eliminates continuation approximation bias on Turn check-raises/overbets AND supplies zero-neural-error cross-street BR-CFVs (`TurnRiverBridge`) directly into River Safe Re-Solving.

### `PDRVN014` (`SmoothSprSobolevNet` + Exact Draw/Blocker Geometry) Inductive Biases

`flop_end_v14_champ_c48_r2.pdrvn` embeds exact poker domain invariants directly into the network topology:

1. **Exact Equity, 6-Card Turn Equity & Runout Volatility Features:** Each Flop leaf computes exact 1,176-runout 7-card showdown equity (cached pairwise matrix GEMV), exact 49-turn 6-card equity (`eq6`), `eq6 - eq7` draw-realization gap, and exact deterministic, suit-invariant 49-turn equity standard deviation (`vol`) and nut probability (`nut_prob`).
2. **Exact $S_4$-Invariant Flop Draw & Blocker Geometry (`g_in=57, c_in=24`):** Precomputes a cached board-level `FlopDrawTable` (`< 20 µs` once per board) providing 7 exact combo-level structural indicators (`has_fd`, `has_bdfd`, `has_sd8`, `has_sd4`, `has_bdsd`, `has_nut_flush_blocker`, `eq6 - eq`) and 4 opponent range draw-density aggregates (`opp_fd_share`, `opp_bdfd_share`, `opp_sd8_share`, `opp_sd4_share`) — strictly invariant under all 24 suit permutations (`Gate 3 exact_L1 = xproc_L1 = 0.000000`).
3. **Exact 52×8 Card-Removal Blocker Spectra & 2-Round Polarity-Aware Dominance Transformer:** Quantizes opponent range mass across 8 equity octiles per card, soft-pools ranges onto a `2×16 = 32` bin grid (`equity × volatility`), applies grouped 1D convolution and relative-dominance multi-head self-attention, and decodes via pre-projected `Linear(LayerNorm([own, opp]))`.
4. **Full-SPR Smooth `C^1` Sobolev Architecture & Implicit Zero-Sum Projection:** Smoothly modulates the entire continuation head across `SPR ∈ [0, ∞)` (exact `0.000e0` error at `SPR = 0`), jointly supervised with 1-pass exact Envelope-Theorem Sobolev gradients `dV_OOP/d[ln(1+SPR)]`, and enforces exact `[0, 1 + SPR]` box bounds and zero-sum conservation (`E[EV_OOP] + E[EV_IP] = Pot`) at every leaf.
5. **Low-Reach Counterfactual Supervision:** Trained with `low_reach_mix` (`0.60` range-weighted + `0.25` sqrt-reach + `0.15` uniform strictly over `r > 0` active combos) and `10%` `r_own` dropout so low-reach counterfactual combos (e.g. suited-wheel / BDFD check-calls and check-raises) maintain accurate continuation values without supervising zero-reach sentinel slots.

---

## 4. Game-Theoretic Integrity & Stability Mechanisms

- **Public-Only Subgame Construction:** Subgame ranges depend strictly on public state and public belief (never injecting Hero's private hole cards into range selection), preventing private-information leakage.
- **Deterministic Multi-Threaded CFR Reduction:** Parallel `NodeLocalKind::Chance` traversals write to indexed buffers and accumulate in canonical index order, eliminating floating-point thread-order non-determinism across multi-threaded runs.
- **Board-Suit Automorphism Preservation:** `BeliefState::to_range_spec` canonicalizes verified board-suit orbits (`G`-orbits within `5e-5 * max_w`) and performs whole-orbit `class_169`-stratified truncation when capped, guaranteeing exact suit-symmetry invariance (`0.000000` L1 across River, Two-Tone Flop, and Monotone Flop both in-process and cross-process).
- **Exact Zero-Approximation Flop Suit Isomorphism:** On symmetric boards (`S_2` Two-Tone/Paired = `71.8%` of Flops; `S_3` Monotone/Trips = `5.4%`; total `77.2%`), both exact 49-turn equity feature sweeps (`FlopIsoPlan`) and `PDRVN014`/`PDRVN006` neural leaf evaluation (`LeafOrbitPlan`) dynamically verify range invariance along minimal group generators and deduplicate canonical orbit computations while preserving every 52-card removal table exactly (`max_err < 5e-4`, automatic fallback if ranges break symmetry).
- **Exact Executed-Policy Belief Ledger:** Hero's own belief updates record Hero's exact executed purified policy per street, avoiding belief drift when the opponent takes off-tree sizes later in the hand.
- **Low-Reach Time-Average Stability:** `NodeLocalCfrSolver` applies a reach floor (`eff_r = max(own_reach, 1e-6 * root_weight)`) during `strategy_sum` accumulation and restricts instantaneous `reg_strat` fallback strictly to `denom <= 1e-12`, eliminating 0%↔100% last-iterate strategy oscillation on low-reach raise nodes.
- **Action Purification (5% Threshold):** Both Preflop and Postflop action sampling prune `<5%` DCFR+ residual tail actions (preserving single highest-probability fallback if needed), preventing low-probability solver noise from executing in live hands.
- **Dual-Size Villain 3-Bet Belief Protection & Self-Consistent Preflop `v_alt`:** Prevents single-size 3-bettors from having `AA/KK/AK` underweighted relative to suited connectors, and always computes parent baseline counterfactual values with the loaded `PDRPFVN1` model during off-tree preflop safe re-solving.

---

## 5. Objective Evaluation & Benchmark Results

All benchmarks below evaluate the promoted production stack (`v14_champ` with `flop_end_v14_champ_c48_r2.pdrvn`) with **zero opponent-specific tuning**.

### 5.1 Flop-End Continuation ValueNet Progression (`sob_val_300` & 16-Spot Exact 49×48 Flop-to-River Oracle)

Evaluated on 300 held-out exact 49-Turn×48-River Flop-End ground-truth spots (`sob_val_300`) and 16 full-tree exact 49×48 Flop-to-River Nash equilibria across SRP, 3BP, 4BP, and Limped pots (zero variance):

| Model | `sob_val_300` `V_MAE` | `sob_val_300` `EV_MAE` | Sobolev `dV/d[ln(1+s)]` `r` / `Sign(\|dV\|>=2e-3)` | 16-Spot Oracle `AvgEVL` | 16-Spot `vsCBL` | 16-Spot `AvgTV` |
|---|---:|---:|---:|---:|---:|---:|
| `PDRVN010` (`v12_final` baseline) | `0.02232` | — | — | — | — | — |
| `PDRVN013-Champ179k` (`v13`) | `0.01665` | `0.00310` | `0.9807` / `86.5%` | `3.55` | `4.17` | `0.140` |
| **`PDRVN014-Champ179k` (`v14_champ`)** | **`0.01404` (`-15.7%`)** | **`0.00287` (`-7.4%`)** | **`0.9826` / `91.2%`** | **`2.80` (`-21.1%`)** | **`2.43` (`-41.7%`)** | **`0.120`** |

- **`sob_val_300` SPR Strata (`V_MAE` `V13 → V14`):** `[0.3,1.5): 0.00918 → 0.00827`, `[1.5,4.0): 0.01563 → 0.01331`, `[4.0,10.0): 0.02022 → 0.01679` (Sobolev `r: 0.580 → 0.754`, `Sign: 62.9% → 84.3%`), `[10,+∞): 0.02180 → 0.01797`.
- **16-Spot Exact Oracle Pot Types (`AvgEVL` `V13 → V14`):** `SRP 2.21 → 1.33`, `3BP 6.94 → 5.78`, `4BP 6.29 → 4.58`, `Limp 0.80 → 0.70` (latency `0.998×`).
- **Diagnostic `9s Qh Th` 3BP vs 75% C-Bet Exact 49×48 Autopsy:** BDFD premium `AsQs − AcQc` improved from `+0.0141` (`V13`) to **`+0.0760`** (`V14`, exact GT `+0.0651`); range-weighted leaf `V_MAE` dropped **`0.0292 → 0.0165 (-43.5%)`**; spurious folding collapsed (`AsQs` Fold `90.5% → 0.0%`, `KsTs` `91.5% → 6.9%`, `AsAh` `44.1% → 0.0%`).

### 5.2 Independent Third-Party Exact Solver (`b-inary/postflop-solver`, Zero Variance, Fixed Iters `96/64/768`)

Evaluated against an unmodified third-party PioSOLVER-grade Rust exact solver (`b-inary/postflop-solver`) across the canonical 10-spot (`core10`) and expanded 20-spot (`ext20`) suites:

| Suite & Evaluation Condition | `PDRVN010` (`v12_final`) | `PDRVN013-Champ179k` | **`PDRVN014-Champ179k`** | Change (`V14` vs `V13`) |
|---|---:|---:|---:|---:|
| **`core10` Own Ranges — Mean `NLockBR`** | `+67.6 mBB` | `+66.9 mBB` | **`+59.3 mBB`** | **`-11.4%` (all-time best)** |
| **`core10` Exact Oracle Ranges — Mean `NLockBR`** | — | `+45.5 mBB` | **`+38.3 mBB`** | **`-15.8%`** |
| `core10` `flop_3bp_vs_75p` (Exact Ranges) `EVL` / `NLockBR` | — | `+141.0` / `+128.5` | **`+65.9` / `+80.8 mBB`** | **`-53.3%` / `-37.1%`** |
| `ext20` Flop 5 Spots Sum `NLockBR` | — | `+893.2 mBB` | **`+824.9 mBB`** | **`-7.6%` (wins 4/5)** |
| `ext20` Turn 5 Spots Sum `NLockBR` | — | `+1,443.2 mBB` | **`+1,269.0 mBB`** | **`-12.1%`** |
| `ext20` 19/20 Non-Outlier Mean `NLockBR` | — | `+178.2 mBB` | **`+168.8 mBB`** | **`-5.3%`** |
| `ext20` All 20 Spots Mean `NLockBR` *(incl. `riv_4bp_vs_75p`)* | `+271.0 mBB` | `+252.6 mBB` | `+280.8 mBB` | *see note below* |

> **Honest `ext20` Outlier Note:** The single `ext20` regression (`riv_4bp_vs_75p`: `+1,667 → +2,408 mBB`) occurs on a cold River spot (`Ks8d3c 5h 2s`, `b225b900b2250c/kk/kk/`) where `bench_pokedr` evaluates River against unfiltered preflop 4BP ranges (`FBP_IP`) while the live agent filters IP's range across Flop/Turn `kk/kk` (compounded by upstream 4BP preflop range drift — see Section 7).

### 5.3 Variance-Reduced Local Best Response (Plan-B `RB-v2` MultiSize LBR, Lisý & Bowling 2017)

`pokedr-cli eval-lbr` implements a mathematically unbiased **Rao-Blackwellized Multi-Runout LBR** (`LbrEstimator::RaoBlackwell`) combining decoupled per-pair Common Random Numbers (CRN), antithetic 1,326-hand strength pairing, public-state `hero_reach` integration, exact 1,081-Flop / 46-Turn All-In EV, exact card-removal ancestral Flop sampling, texture-stratified Systematic PPS Turn runouts (`turn_runouts=4`), and exact postflop facing-bet terminal separation with Russian Roulette (~`25–30×` lower absolute variance; ~`100×` lower paired variance with CRN `r = 0.7749`).

Apples-to-apples **Hardened `MultiSize` LBR** (`Fold / Call / 0.25p / 0.5p / 1p / 2p / 4p / All-In`, 400 hands = 200 identical CRN pairs across `s60001..s60004`, deterministic `--fixed-iters 48,32,384`):

| Model | `s60001` | `s60002` | `s60003` | `s60004` | **Pooled 400h LBR (`BB/100`)** | Street Breakdown (`PF / Flop / Turn / River`) |
|---|---:|---:|---:|---:|---:|---|
| `PDRVN013-Champ179k` | `-9.31 ± 128.0` | `-52.77 ± 109.3` | `-28.20 ± 76.7` | `+118.25 ± 114.3` | `+6.99 ± 54.72` (`+2,798`) | `+50 / +37,447 / +332 / -35,031` |
| **`PDRVN014-Champ179k`** | **`-31.78 ± 121.0`** | **`-54.93 ± 127.9`** | **`-42.09 ± 93.5`** | **`+65.66 ± 114.5`** | **`-15.79 ± 57.42` (`-6,314`)** | `+50 / +35,628 / +4,941 / -46,933` |
| **Paired `Δ(V14 − V13)`** | `-22.47` | `-2.16` | `-13.89` | `-52.59` | **`-22.78 ± 37.70` (`z=-1.18`, 4/4 seeds)** | CRN pair correlation `r = 0.7749` |

*(Negative LBR winrate means the omniscient-range MultiSize LBR attacker loses chips to the agent.)*

### 5.4 Live Duplicate Head-to-Head (`V14-Champ179k` vs `V13-Champ179k`, 6,000 Hands)

6,000-hand live `--mode match` duplicate match (`3,000` mirrored deal pairs across 4 independent seeds `s81001..s81004`), identical stack except Flop-End ValueNet (`V14` vs `V13`):

| Metric | Value (`n = 6,000` hands / `3,000` duplicate pairs) |
|---|---:|
| **Paired Duplicate Raw** | **`+36.70 ± 37.40 BB/100`** (`+367.0 mBB/hand`, `+220,223` chips, `z = +1.92`, 3/4 seeds positive) |
| **Paired Duplicate All-In EV** | **`+29.10 ± 36.13 BB/100`** (`+291.0 mBB/hand`, `+174,587` chips, `z = +1.58`) |
| **3BP+ Pots (`n = 1,046`)** | **`+196,325` chips** (`BB 3BP+: +184,337`, `SB 3BP+: +11,988` — `89%` of total gain) |
| **Live Flop Latency Ratio** | `V14` avg `760.3 ms` vs `V13` avg `763.2 ms` (**`0.996×`**, zero overhead) |

### 5.5 Historical Public External Benchmark (Slumbot 200 BB HUNL, `v12_final` Reference)

Evaluated via the public Slumbot HTTP API across 4 independent sessions totaling **8,000 hands** on the prior `v12_final` (`PDRVN010`) baseline (all 4 sessions positive):
- **Raw Winrate:** `+32.74 ± 36.89 BB/100` (`+261,891` chips, `z=+1.74`)
- **All-In EV / True AIVAT:** `+27.45 ± 34.80` / `+28.75 ± 34.74 BB/100`

### 5.6 Automated Verification & Regression Audit Suite

- Release unit test suite (`pokedr-agent`): **`67 / 67` tests PASS** (0 failed, 4 ignored microbenchmarks), covering exact $S_4$ draw-table invariance, `PDRVN014` Rust↔PyTorch parity (`max_g_err <= 2.09e-7`, `max_f_err <= 2.80e-5`, `max_v_err <= 1.62e-3`), BF16/INT8 quantization round-trip, and Plan-B LBR unbiasedness tests.
- **Automated 4-Gate End-to-End Audit Suite (`scripts/audit_suite.py`):** Deterministically verifies (1) Preflop continuous 3-bet/4-bet/5-bet OOD monotonicity, (2) River `0.25p–4.0p` MDF monotonicity & nut-defense floor, (3) Within-tree and cross-process suit symmetry & private-information non-leakage (**`exact_L1 = xproc_L1 = 0.000000`** on River 4-flush, Two-Tone Flop, and Monotone Flop), and (4) 8 historic catastrophe & convergence-floor checks (`>= 64` iters, `< 5%` forbidden spew; `p211a`/`p211b` calibrated against exact 49×48 `b-inary` GTO on `6hQsQd`, where `5c4c` is a genuine `+EV` `57.5%` 3-bet bluff while `5c3c`/`4c3c` fold `99.7%`/`99.9%`). **ALL 4 GATES PASS (0 violations).**

---

## 6. Usage

Build the release binary and start the JSON-lines stdio agent:

```bash
cargo build --release --bin pokedr-cli

# Optional: convert FP32 ValueNets to compact BF16 (3.21 MiB total) or per-row INT8 (1.89 MiB total)
./target/release/pokedr-cli quantize-model \
  --input <models>/flop_end_v14_champ_c48_r2.pdrvn \
  --output <models>/flop_end_v14.int8.pdrvn \
  --codec int8

# Start the JSON-lines stdio agent (loads FP32, BF16, or INT8 artifacts transparently)
./target/release/pokedr-cli agent-stdio \
  --mode match \
  --seed 42 \
  --preflop-bp <models>/preflop_200bb_pdrpf3_v3.pdrpf \
  --preflop-vnet <models>/preflop_flop_avg_v2.pdrpfvn \
  --flop-vnet <models>/flop_end_v14_champ_c48_r2.pdrvn \
  --safe-river-vnet <models>/river_v6_r2_100k_c48.pdrvn

# Run variance-reduced Plan-B MultiSize LBR
./target/release/pokedr-cli eval-lbr \
  --mode match --lbr-mode multisize --lbr-estimator rb --turn-runouts 4 \
  --fixed-iters 48,32,384 --pairs 50 --seed 60001 \
  --preflop-bp <models>/preflop_200bb_pdrpf3_v3.pdrpf \
  --preflop-vnet <models>/preflop_flop_avg_v2.pdrpfvn \
  --flop-vnet <models>/flop_end_v14_champ_c48_r2.pdrvn \
  --safe-river-vnet <models>/river_v6_r2_100k_c48.pdrvn

# Run automated 4-gate deterministic audit suite
python3 scripts/audit_suite.py
```

> **Note:** Omit `--turn-vnet` and `--safe-turn-vnet` so the agent runs the exact 48-river explicit Turn→River solver and feeds zero-neural-error `TurnRiverBridge` constraints into River solving.

---

## 7. Known Limitations, Risks & Responsible Use

1. **Game Format Scope:** Calibrated exclusively for **2-player 200 BB HUNL with zero rake**. Shallow stacks (`<50 BB`), deep stacks (`>300 BB`), high-rake structures, and 3+ player (multi-way) pots are outside the trained/solved specification.
2. **Upstream 3BP / 4BP Preflop Range Drift (Active Priority):** While `PDRVN014-Champ179k` substantially improved Flop-End continuation accuracy (`core10` exact-range `NLockBR = +38.3 mBB`), the current preflop blueprint (`preflop_200bb_pdrpf3_v3.pdrpf`) and `preflop_flop_avg_v2.pdrpfvn` were built on an earlier pre-`V14` Flop-Root evaluator and exhibit visible 3BP/4BP range distortion (over-3-betting and over-calling 4-bets with low pocket pairs `22–77`, under-trapping `AA/KK/QQ/AKs` in 3BP/4BP calling ranges, and calling low suited trash in 3BPs). Rebuilding the Flop-Root / PreflopFlopAvgNet / 200 BB Preflop Blueprint pipeline on top of `V14` is the primary remaining gap between own-range (`+59.3 mBB`) and exact-range (`+38.3 mBB`) `core10` performance and `ext20` 4BP spots.
3. **Hardware-Dependent Iteration Depth:** Match mode operates under wall-clock decision budgets (`flop=450ms, turn=400ms, river=300ms`) with minimum iteration floors (`>=32` Flop/Turn, `>=64` Flop raise refinement & River). Slower CPUs will complete fewer iterations per wall-clock budget; deterministic audits should set `--fixed-iters` / `POKEDR_AUDIT_FIXED_ITERS`.
4. **GTO vs Exploitative Play:** The agent is designed for low exploitability (near-Nash defense), not adaptive opponent modeling; against weak or severely imbalanced opponents, a dedicated exploitative agent can achieve higher winrates at the cost of higher exploitability.
5. **Ethical & Fair-Play Notice:** This software is intended strictly for **game-theory research, AI benchmarking, and offline post-hand study**. Using real-time solver assistance (RTA) in live online poker games violates platform terms of service and fair-play standards and is explicitly discouraged.
