# pokedr-gto HUNL 200BB System & Model Card (`v12_final`)

**System Name:** `pokedr-gto` (`pokedr-agent` + `pokedr-core` + `pokedr-cli`)  
**Version / Commit Base:** `v12_final` (`feat/hunl-agent`)  
**Domain:** 2-Player Heads-Up No-Limit Texas Hold'em (HUNL), 200 BB deep, zero rake (`SB=50, BB=100, Stack=20,000`)  
**Total Model Footprint:** `6.01 MiB` (FP32) / **`3.18 MiB` (BF16, `1.89×`)** / **`1.88 MiB` (per-row INT8, `3.20×`)** across all artifacts (`~1.51M` neural parameters + `268 KiB` preflop blueprint)  

---

## 1. System Overview

`pokedr-gto` is a real-time game-theoretic (near-Nash / GTO) poker-playing and analysis system for 200 BB Heads-Up No-Limit Texas Hold'em. Rather than relying on monolithic end-to-end neural policies or heavy hand-bucketing abstractions, it combines:

1. **Exact uncompressed full-range DCFR+ subgame solving** (`NodeLocalCfrSolver`),
2. **Compact, domain-invariant neural continuation value networks** (`~0.24M–0.64M` parameters) encoding poker-specific structural invariants (exact 7-card equity, runout volatility, card-removal blocker spectra, 2D equity–volatility dominance, anti-symmetric strategic transfer, differentiable raise subgame payoff, and exact box-constrained zero-sum projection), and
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

    PF -->|Flop| FL["Street-Anchored Full-Range DCFR+<br/>BeforeChance(Flop) + PDRVN010 Flop-End Net<br/>(uncompressed active range, min_rel=1e-4)"]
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
| **Flop** | Depth-limited `BeforeChance(Flop)` DCFR+ (`alpha=1.5, gamma=3.5`) + Step-2 Flop raise refinement | **None** (`max_combos=None`, `min_rel=1e-4` dead-combo filter) | `PDRVN010` `LegalRaiseDiffGameNet` (zero-sum projected per leaf); cached `FlopAllInMatrix`, `FlopActivePlan`, and exact zero-approximation `S_2`/`S_3` suit-orbit isomorphism (`FlopIsoPlan` + `LeafOrbitPlan`) |
| **Turn** | **Exact explicit 48-River Turn→River DCFR+** (`DepthLimit::None`) | **None** (`max_combos=None`, `min_rel=1e-4`; cold replay capped `<=140` with bridge disabled) | Exact 48-river showdown expansion (no neural Turn ValueNet bias); exports exact `TurnRiverBridge` BR-CFVs to River |
| **River** | Exact uncompressed River DCFR+ (`<=1,024` iters) | **None** (`max_combos=None`, `min_rel=0.0` — all legal combos kept) | Warm: exact `TurnRiverBridge` Bounded CFR-D (`min_enter=0.75`); Cold: `PDRVN006` River-Root Safe ValueNet; low-reach (`<0.5%`): exact `Maxmargin` nested fallback |

---

## 3. Model Card (Production Artifact Stack)

The production stack consists of four compact binary artifacts totaling **`6.01 MiB` (FP32)**, transparently compressible via `pokedr-cli quantize-model` into self-describing **`PDRVNQ01` / `PDRPFQ01`** containers at **`3.18 MiB` (BF16, `1.89×`)** or **`1.88 MiB` (per-row symmetric INT8, `3.20×`)**:

| Component | Artifact | Format Magic | FP32 | BF16 | INT8 | Parameters / Structure | Role |
|---|---|---|---:|---:|---:|---|---|
| **Preflop Blueprint** | `preflop_200bb_pdrpf3_v3.pdrpf` | `PDRPF003` | `268 KiB` | `268 KiB` | `268 KiB` | 58 decision nodes, 2,500 DCFR+ iters, `0.6875 bb/100` exploitability | 200 BB multi-sizing preflop blueprint + stored node BR-CFVs |
| **Preflop Continuation Net** | `preflop_flop_avg_v2.pdrpfvn` | `PDRPFVN1` / `PDRPFQ01` | `919 KiB` | `469 KiB` | `293 KiB` | `~235K` params (`hidden=128, d_hand=64, tokens=16, heads=4, buckets=16`; `u16` exact equity table) | Flop-averaged 169-class counterfactual value estimator for real-time off-tree preflop solving |
| **Flop-End ValueNet** | `flop_end_v12_c48_r2_g52_ep24.pdrvn` | `PDRVN010` / `PDRVNQ01` | `2.44 MiB` | `1.24 MiB` | `688 KiB` | `~640K` params (`g_in=52, c_in=16, g_h=256×3, ctx=160, c_h=48, 2×16 bins, 4h, 2 rounds`) | Depth-limited Flop continuation leaf evaluator (`LegalRaiseDiffGameNet`) |
| **River-Root Safe ValueNet** | `river_v6_r2_100k_c48.pdrvn` | `PDRVN006` / `PDRVNQ01` | `2.41 MiB` | `1.22 MiB` | `675 KiB` | `~631K` params (`g_in=52, c_in=16, g_h=256×3, ctx=160, c_h=48, 32 bins, 4h, 2 rounds`) | River-root Safe Re-Solving `v_alt` fallback when `TurnRiverBridge` is unavailable |
| **Total Production Stack** | — | — | **`6.01 MiB`** | **`3.18 MiB`** | **`1.88 MiB`** | `~1.51M` neural params + blueprint (`1.97×` BF16 / `3.65×` INT8 on ValueNets) | Transparent auto-decode at load time |

> **Why no Turn ValueNet?** Ablations against exact ground-truth solvers demonstrated that solving the Turn→River subtree explicitly across all 48 rivers (`DepthLimit::None`) with full uncompressed active ranges eliminates continuation approximation bias on Turn check-raises/overbets AND supplies zero-neural-error cross-street BR-CFVs (`TurnRiverBridge`) directly into River Safe Re-Solving.

### `PDRVN010` (`LegalRaiseDiffGameNet`) Inductive Biases

`flop_end_v12_c48_r2_g52_ep24.pdrvn` embeds poker domain invariants directly into the network topology:

1. **Exact Equity & Runout Volatility Features:** Each Flop leaf computes exact 1,176-runout 7-card showdown equity (cached pairwise matrix GEMV) and exact deterministic, suit-invariant 49-turn 6-card equity standard deviation (`vol`) and nut probability (`nut_prob`).
2. **Exact 52×8 Card-Removal Blocker Spectra:** Quantizes opponent range mass across 8 equity octiles per card to capture exact nut-flush and straight blocker removal without quadratic combo-pair attention.
3. **2-Round Split-Card Blocker + 2D Polarity-Aware Dominance Transformer:** Soft-pools ranges onto a `2×16 = 32` bin grid (`equity × volatility`), applies grouped 1D convolution and relative-dominance multi-head self-attention, and decodes via an exact algebraic pre-projected `Linear(LayerNorm([own, opp]))` readout.
4. **Exact Inclusion-Exclusion Legal Bin-Pair Density (`Jn`):** Computes `J[k,l] = clamp(m_O[k] m_I[l] - Σ_c C_O[c,k] C_I[c,l] + Σ_h A[h,k] B[h,l], 0)` in `O(52·B² + N)` time so card-removal legality is respected in bin interactions.
5. **Anti-Symmetric Strategic Transfer & Differentiable 1-Street Raise Game Head:** Adds a skew-symmetric range-interaction transfer term (`Σ w_o t_o + Σ w_i t_i = 0`) and a differentiable 3-sizing bet/call/raise continuation payoff layer, gated smoothly as `SPR → 0`.
6. **Exact Box-Constrained Zero-Sum Projection:** Projects predicted conditional EVs onto `[0, 1 + SPR]` while strictly enforcing `E[EV_OOP] + E[EV_IP] = Pot` at every leaf.

---

## 4. Game-Theoretic Integrity & Stability Mechanisms

- **Public-Only Subgame Construction:** Subgame ranges depend strictly on public state and public belief (never injecting Hero's private hole cards into range selection), preventing private-information leakage.
- **Deterministic Multi-Threaded CFR Reduction:** Parallel `NodeLocalKind::Chance` traversals write to indexed buffers and accumulate in canonical index order, eliminating floating-point thread-order non-determinism across multi-threaded runs.
- **Board-Suit Automorphism Preservation:** `BeliefState::to_range_spec` canonicalizes verified board-suit orbits (`G`-orbits within `5e-5 * max_w`) and performs whole-orbit `class_169`-stratified truncation when capped, guaranteeing exact suit-symmetry invariance (`L1 <= 1.2e-5` River, `0.000000` Flop even across separate processes).
- **Exact Zero-Approximation Flop Suit Isomorphism:** On symmetric boards (`S_2` Two-Tone/Paired = `71.8%` of Flops; `S_3` Monotone/Trips = `5.4%`; total `77.2%`), both exact 49-turn equity feature sweeps (`FlopIsoPlan`) and `PDRVN010`/`PDRVN006` neural leaf evaluation (`LeafOrbitPlan`) dynamically verify range invariance along minimal group generators (`1–2` checks) and deduplicate canonical orbit computations while preserving every 52-card removal table exactly (`max_err < 5e-4`, automatic fallback if ranges break symmetry).
- **Exact Executed-Policy Belief Ledger:** Hero's own belief updates record Hero's exact executed purified policy per street, avoiding belief drift when the opponent takes off-tree sizes later in the hand.
- **Low-Reach Time-Average Stability:** `NodeLocalCfrSolver` applies a reach floor (`eff_r = max(own_reach, 1e-6 * root_weight)`) during `strategy_sum` accumulation and restricts instantaneous `reg_strat` fallback strictly to `denom <= 1e-12`, eliminating 0%↔100% last-iterate strategy oscillation on low-reach raise nodes.
- **Action Purification (5% Threshold):** Both Preflop and Postflop action sampling prune `<5%` DCFR+ residual tail actions (preserving single highest-probability fallback if needed), preventing low-probability solver noise from executing in live hands.
- **Dual-Size Villain 3-Bet Belief Protection:** When facing a Villain non-jam preflop raise strictly smaller than the largest nearby blueprint raise size, observation likelihood blends nearby raise distributions (`0.35 * p_size + 0.65 * avg_nearby_p`), preventing single-size 3-bettors from having `AA/KK/AK` underweighted by 3×–5× relative to suited connectors.
- **Self-Consistent Preflop `v_alt`:** Real-time preflop safe re-solving always computes parent baseline counterfactual values with the loaded `PDRPFVN1` model rather than mixing `FlopVnet`-derived blueprint values with a `PDRPFVN1`-evaluated child tree.

---

## 5. Objective Evaluation & Benchmark Results

All benchmarks below evaluate the locked production stack (`v12_final`, commit `350d800`, `match` mode) with **zero opponent-specific tuning**.

### 5.1 Independent Third-Party Exact Solver (`b-inary/postflop-solver`, Zero Variance)

Evaluated against an unmodified third-party PioSOLVER-grade Rust exact solver (`b-inary/postflop-solver`) across 10 canonical 200 BB HUNL spots covering River, Turn, and Flop (SRP & 3BP, standard bets, 150%–250% overbets, and pot-sized check-raises):
- **Node EV-Loss (`EVL mBB` / `%P`):** Exact expected value lost by the agent's strategy vs the exact Nash equilibrium at the target node.
- **Nodelocked Best-Response Loss (`NLockBR`):** Root-level `mBB/hand` lost when the agent's strategy is nodelocked at the target node and the third-party solver re-solves an exact counter-strategy from the street root.

| Spot | Oracle `[F/C/R%]` | `v12_final` `[F/C/R%]` | `v12_final` EVL (`mBB`) | `v12_final` EVL (`%Pot`) | `v12_final` NLockBR (`mBB`) |
|---|---:|---:|---:|---:|---:|
| `riv_srp_dry_vs_75p` | `48.1 / 39.6 / 12.3` | `33.4 / 50.1 / 16.5` | `+52.9` | `1.32%` | `+39.5` |
| `riv_srp_dry_vs_150p_ob` | `64.9 / 28.5 / 6.6` | `53.5 / 43.5 / 3.0` | `+106.6` | `2.67%` | `+37.8` |
| `riv_srp_wet_vs_250p_ob` | `74.5 / 22.2 / 3.3` | `71.9 / 12.2 / 15.9` | `+254.3` | `6.36%` | `+14.8` |
| `riv_srp_vs_pot_raise` | `66.5 / 30.3 / 3.2` | `44.1 / 51.4 / 4.5` | `+111.5` | `2.79%` | `+15.3` |
| `riv_3bp_vs_100p` | `57.5 / 35.8 / 6.6` | `57.4 / 23.4 / 19.2` | `+268.9` | `1.49%` | `+145.2` |
| `turn_srp_vs_75p` | `47.3 / 48.5 / 4.2` | `35.1 / 55.8 / 9.1` | `+87.2` | `2.18%` | `+85.9` |
| `turn_srp_vs_150p_ob` | `63.4 / 36.0 / 0.6` | `55.1 / 42.3 / 2.6` | `+154.2` | `3.85%` | `+49.9` |
| `turn_3bp_vs_pot_xr` | `59.8 / 40.2 / 0.0` | `53.9 / 45.8 / 0.3` | `+153.3` | `0.85%` | `+12.3` |
| `flop_3bp_vs_75p` | `46.6 / 46.7 / 6.6` | `27.0 / 65.8 / 7.2` | `+221.6` | `1.23%` | `+218.9` |
| `flop_3bp_vs_pot_xr` | `60.9 / 23.2 / 15.9` | `46.8 / 40.3 / 12.9` | `+255.4` | `1.42%` | `+32.9` |
| **10-Spot Mean (`v12_final`, deterministic `Chance` + orbit-preserving belief)** | — | — | **`+161.0`** | **`2.12%`** | **`+65.2`** |
| *Prior `v12_final` (`350d800`)* | — | — | *`+166.6`* | *`2.42%`* | *`+65.2`* |
| *Frozen `v2` Baseline (reference)* | — | — | *`+538.9`* | *`4.33%`* | *`+100.1`* |
| **Relative Reduction vs `v2`** | — | — | **`-70.1%`** | **`-51.0%`** | **`-34.9%`** |

#### Expanded 20-Spot Suite (`ext20`) & Compact Quantized Model Parity (`FP32` vs `BF16` vs `INT8`)

- **Expanded `ext20` Suite** adds 10 broader spots (Limped River/Turn, 4-Bet Pot River/Turn, SRP OOP Donk, River vs Check-Raise, 3BP 4-Flush Overbet, Paired/Monotone/4BP Flops): 20-spot mean `EVL = +403.5 mBB/hand (2.73% pot) | NLockBR = +271.0 mBB/hand`, highlighting 4-bet-pot cold-river belief divergence (`riv_4bp_vs_75p`) and River-vs-check-raise (`riv_srp_vs_xr`) as top future improvement targets.
- **Exact Fixed-Iteration Quantization Parity (`core10`, fixed iters `96 / 64 / 768`, zero wall-clock noise):**

| Artifact Stack | Bundle Size | Compression | `core10` Mean EVL (`mBB` / `%Pot`) | `core10` Mean NLockBR (`mBB`) | `flop_3bp_vs_75p` EVL | 4-Gate Deterministic Audit |
|---|---:|---:|---:|---:|---:|---|
| **FP32 (`PDRVN010`/`006`/`PDRPFVN1`)** | `6.01 MiB` | `1.00×` | `+258.8` (`2.80%`) | `+67.6` | `+227.5 mBB` (`1.26%`) | **PASS (0 violations)** |
| **BF16 (`PDRVNQ01`/`PDRPFQ01`)** | **`3.18 MiB`** | **`1.89×`** | **`+256.7`** (`2.87%`) | **`+63.4`** | **`+224.4 mBB`** (`1.25%`) | **PASS (0 violations)** |
| **INT8 (`Int8PerRow`, `PDRVNQ01`/`PDRPFQ01`)** | **`1.88 MiB`** | **`3.20×`** | **`+212.1`** (`2.63%`) | **`+63.5`** | **`+227.4 mBB`** (`1.26%`) | **PASS (0 violations)** |

*(On the 9 non-Step-2-XR `core10` spots, FP32 / BF16 / INT8 average `+151.1` / `+153.7` / `+156.6 mBB` EVL — within `<0.07%` pot across `3.20×` compression.)*

#### Exact Flop Suit Isomorphism Speedup (Zero Approximation, Paired Per-Thread CPU-Time)

| Board Texture | Symmetry Group | Hold'em Flop Share | Equity Features Speedup | Full Leaf Eval Speedup | Parity Error (`max_err`) |
|---|---:|---:|---:|---:|---:|
| **Rainbow** (`As7h2c`) | `S_1` | `22.8%` | `1.01×` | `1.05×` | `0.0` (exact) |
| **Two-Tone** (`9sQhTh`) | `S_2` | `55.1%` | **`1.30×`** | **`1.29×`** | `< 5e-4` |
| **Paired Rainbow / Two-Tone** (`9s9cJh`, `6hQsQd`) | `S_2` | `16.7%` | **`1.24–1.28×`** | **`1.25–1.28×`** | `< 5e-4` |
| **Monotone / Trips** (`As8s4s`, `5h5d5c`) | `S_3` | `5.4%` | **`1.87–1.94×`** | **`1.63–1.66×`** | `< 5e-4` |

### 5.2 Local Best Response (LBR, Lisý & Bowling 2017)

Exploitability lower-bound testing against an omniscient-range LBR attacker (negative values indicate LBR loses chips to the agent; lower is stronger):

| LBR Suite | Attacker Action Set | Hands | LBR Winrate (`BB/100`) | Total LBR Chips | Street Breakdown (`PF / Flop / Turn / River`) |
|---|---|---:|---:|---:|---|
| **`PostflopFcpa` LBR** (`s50001+s50002`) | Fold / Call / Pot / All-In | 480 | **`-90.40 ± 213.2`** | `-43,390` | `-775 / +5,571 / -8,275 / -39,911` (2/2 seeds negative) |
| **Hardened `MultiSize` LBR** (`s60001..s60005`) | Fold / Call / `0.25p` / `0.5p` / `1p` / `2p` / `4p` / All-In | 500 | **`-36.86 ± 193.3`** | `-18,432` | `-575 / +32,465 / -22,643 / -27,679` (3/5 seeds negative) |

### 5.3 Public External Agent Benchmark (Slumbot 200 BB HUNL)

Evaluated via the public Slumbot HTTP API across 4 independent sessions totaling **8,000 hands** (all 4 sessions positive; audited with exact All-In EV and unbiased True AIVAT):

| Metric | Value (`n = 8,000` hands) |
|---|---:|
| **Raw Winrate** | **`+32.74 ± 36.89 BB/100`** (`+327.4 mBB/hand`, `+261,891` chips, `z=+1.74`) |
| **All-In EV** | **`+27.45 ± 34.80 BB/100`** (`+274.5 mBB/hand`, `+219,590` chips) |
| **True AIVAT** | **`+28.75 ± 34.74 BB/100`** (`+287.5 mBB/hand`, `+230,021` chips) |
| **Position Split** | `SB (IP): +60.89 ± 52.79 BB/100 (z=+2.26)` \| `BB (OOP): +4.59 ± 51.53 BB/100` |
| **Red / Blue Line** | `Non-Showdown (Red): +5.67 BB/100` \| `Showdown (Blue): +27.07 BB/100` |
| **3BP+ Pots** | `SB 3BP+: +95.70 BB/100 (+74,649)` \| `BB 3BP+: +159.83 BB/100 (+144,805)` |
| **Core HUD Profile** | `SawFlop 67.2%` \| `WWSF 49.1%` \| `WTSD 32.2%` \| `W$SD 49.4%` \| `BB SRP Flop Donk 10.2%` |
| **Terminal Streets** | `Preflop -8.46` \| `Flop +31.51 (z=+2.16)` \| `Turn -1.39` \| `River +88.40 BB/100` |

### 5.4 Duplicate Head-to-Head vs Frozen `v2` Baseline

3,000-hand duplicate match (`1,500` mirrored deal pairs, `seed=41000`) against the frozen `v2` baseline (`PDRPF002` + `v10` Flop ValueNet + `v7` Turn ValueNet):

| Metric | Value (`n = 3,000` hands) |
|---|---:|
| **Raw Winrate** | `-0.01 ± 48.82 BB/100` (`-29` chips) |
| **All-In EV** | **`+11.51 BB/100`** (`+34,516` chips) |
| **True AIVAT** | **`+11.54 BB/100`** (`+34,631` chips) |
| **Street Balance** | `Preflop -2,740` \| `Flop +293` \| `Turn +4,233` \| `River -1,815` |
| **3BP+ Balance** | `SB 3BP+: +28.54 BB/100 (+7,191)` \| `BB 3BP+: +106.81 BB/100 (+28,946)` |

### 5.5 Automated Verification & Regression Audit Suite

- Full workspace release test suite: **`110 / 110` tests PASS** (`pokedr-core`: 53, `pokedr-agent`: 55, `pokedr-cli`: 2; 3 ignored benchmarks), **0 compiler warnings**.
- **Automated 4-Gate End-to-End Audit Suite (`scripts/audit_suite.py`):** Deterministically verifies (1) Preflop continuous 3-bet/4-bet/5-bet OOD monotonicity, (2) River `0.25p–4.0p` MDF monotonicity & nut-defense floor, (3) Within-tree and cross-process suit symmetry & private-information non-leakage (`exact_L1 = xproc_L1 = 0.000000` on Two-Tone & Monotone Flops; `<= 1.2e-5` on River 4-flush), and (4) all 7 historic catastrophe spots (`>= 64` iters, `< 5%` forbidden spew). **All 4 gates PASS (0 violations) on FP32, BF16, and INT8.**
- **Log Forensic & Unbiased AIVAT Auditor (`scripts/audit_hud.py`):** Computes cross-fitted True AIVAT (automatically incorporating opponent preflop deal basis when 100% of hands reveal hole cards), per-street `p10/min` iteration starvation alerts, and `--forensic N` worst-hand / worst-duplicate-pair diagnostics.

---

## 6. Usage

Build the release binary and start the JSON-lines stdio agent:

```bash
cargo build --release --bin pokedr-cli

# Optional: convert FP32 ValueNets to compact BF16 (3.18 MiB) or per-row INT8 (1.88 MiB)
./target/release/pokedr-cli quantize-model \
  --input <models>/flop_end_v12_c48_r2_g52_ep24.pdrvn \
  --output <models>/flop_end_v12.int8.pdrvn \
  --codec int8

# Start the JSON-lines stdio agent (loads FP32, BF16, or INT8 artifacts transparently)
./target/release/pokedr-cli agent-stdio \
  --mode match \
  --seed 42 \
  --preflop-bp <models>/preflop_200bb_pdrpf3_v3.pdrpf \
  --preflop-vnet <models>/preflop_flop_avg_v2.pdrpfvn \
  --flop-vnet <models>/flop_end_v12_c48_r2_g52_ep24.pdrvn \
  --safe-river-vnet <models>/river_v6_r2_100k_c48.pdrvn

# Run automated 4-gate deterministic audit suite
python3 scripts/audit_suite.py
```

> **Note:** Omit `--turn-vnet` and `--safe-turn-vnet` so the agent runs the exact 48-river explicit Turn→River solver and feeds zero-neural-error `TurnRiverBridge` constraints into River solving.

---

## 7. Known Limitations, Risks & Responsible Use

1. **Game Format Scope:** Calibrated exclusively for **2-player 200 BB HUNL with zero rake**. Shallow stacks (`<50 BB`), deep stacks (`>300 BB`), high-rake structures, and 3+ player (multi-way) pots are outside the trained/solved specification.
2. **Preflop Continuation Sensitivity:** Real-time preflop solving relies on `preflop_flop_avg_v2.pdrpfvn` for off-tree action continuations. Retrained preflop continuation models must be verified for monotonicity across extreme 4-bet/5-bet sizings (`SPR ≈ 0.5–1.5`) before deployment, as OOD cliffs can cause severe all-in/fold distortions.
3. **Residual Abstraction & High-SPR/4BP Gaps:** In the independent third-party exact solver benchmark, residual Node EV-Loss averages `2.12%` pot (`+161.0 mBB/hand`) on `core10` and `2.73%` pot (`+403.5 mBB/hand`) on `ext20`. The largest remaining gaps concentrate in narrow 4-bet pots (`riv_4bp_vs_75p`, `turn_4bp_vs_67p`), River-vs-check-raise (`riv_srp_vs_xr`), and Step-2 Flop check-raise sensitivity, alongside fixed discrete bet-size abstraction on offensive nodes.
4. **Hardware-Dependent Iteration Depth:** Match mode operates under wall-clock decision budgets (`flop=650ms, turn=650ms, river=300ms`) with minimum iteration floors (`>=32` Flop/Turn, `>=64` Flop raise refinement & River). Slower CPUs will complete fewer iterations per wall-clock budget and may run closer to minimum iteration floors on wide-range Flop trees.
5. **GTO vs Exploitative Play:** The agent is designed for low exploitability (near-Nash defense), not adaptive opponent modeling; against weak or severely imbalanced opponents, a dedicated exploitative agent can achieve higher winrates at the cost of higher exploitability.
6. **Ethical & Fair-Play Notice:** This software is intended strictly for **game-theory research, AI benchmarking, and offline post-hand study**. Using real-time solver assistance (RTA) in live online poker games violates platform terms of service and fair-play standards and is explicitly discouraged.
