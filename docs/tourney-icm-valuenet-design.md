# Tournament / General-Utility ValueNet (`PDRVN015-Tourney`) & MTT Engineering Design Memo

> **Status**: Design Memo (peer-reviewed via adversarial game-theory audit).
> **Scope**: Unified postflop ValueNet and solver roadmap covering ChipEV, Malmuth-Harville ICM, FGS, Satellites, PKO / Mystery Bounty, and Cash Rake Cap without brute-force multi-round ReBeL retraining.

---

## 1. Structural Advantage of `pokedr-gto`

`pokedr-gto` already solves **Turn** (`DepthLimit::None`, exact 48-River expansion) and **River** (`DepthLimit::None`) with **zero neural leaf approximation**, and shallow tournament spots ($\text{SPR} \le 1.8$, e.g. $\le 15\text{BB}$ SRP or $\le 35\text{BB}$ 3BP/4BP) can also be solved directly without neural leaves.

Therefore, neural value approximation is only the bottleneck on:
- **`Flop-End` (`BeforeChance(Flop)`)** for $\text{SPR} \in [1.8, 30]$
- **`Flop-Root`** (and its 1,755-flop integral `PreflopFlopAvgNet`) for preflop range solving

---

## 2. Rejected Designs & Mathematical Pitfalls Caught in Review

### 2.1 Why an $K=6\text{–}8$ Bin Distributional Terminal-Chip Head Fails
1. **Non-Zero-Sum Envelope Theorem Breaks (Endogenous Opponent Coercion)**:
   For a utility perturbation $u_O \to u_O + \epsilon h$, OOP's own KKT optimality eliminates $\frac{\partial U_O}{\partial \sigma_O}\frac{\mathrm{d}\sigma_O^*}{\mathrm{d}\epsilon} = 0$, but because $U_O + U_I + U_B = 1$, IP's response shift leaves a non-zero coercion term:
   $$\frac{\mathrm{d}U_O^*}{\mathrm{d}\epsilon}\Big|_{\epsilon=0} = \sum_k p_{O,c}^*(w_k)\,h(w_k) - \frac{\partial U_B}{\partial \sigma_I}\cdot \frac{\mathrm{d}\sigma_I^*}{\mathrm{d}\epsilon}.$$
   Consequently $p_c^*$ itself depends strongly on $(u_O, u_I)$, breaking zero-shot generalization from fixed distributions.
2. **Marginal Flow Antisymmetry Breaks**:
   Independent Softmax heads for OOP and IP violate $\sum_i r_O(i) m_I(i) p_{O,i}(+w_k) \equiv \sum_j r_I(j) m_O(j) p_{I,j}(-w_k)$, creating tail-probability hallucinations at all-in bins.
3. **Coarse-Bin Jensen Bias**:
   On strongly concave ICM curves ($u'' < 0$), $u(S_0 + w_k) > \mathbb{E}[u(S_0 + W) \mid W \in B_k]$ systematically underestimates variance risk premia.
4. **PKO Discontinuity Is a Single Boundary Point**:
   A bounty step jump occurs *only* at the single non-chop knockout boundary ($\xi = 1+s$, $S_{\text{opp}}^{\text{end}} = 0$). Multi-bin interior discretization is unnecessary; a single coupled KO-probability channel suffices in `v2`.

### 2.2 Why Naive Symmetric-Shift Bystander Conservation Fails on Satellites
In raw ICM equity coordinates, a 4-left / 3-seat satellite can have `OOP = 90BB` (nearly locked seat, $\Delta U_O^{\text{pot}} \approx 10^{-4}$) vs `IP = 12BB` (bubble seat, $\Delta U_I^{\text{pot}} \approx 10^{-1}$) — a **1,000x scale mismatch**. Applying an equal shift $-\delta$ to both players blows up the locked stack's predictions by multiple pots and randomizes its Flop strategy.

### 2.3 Why Equal-Spaced Utility Grids Fail Across SPR & Rake Cap
Sampling $u(z)$ uniformly over $[-S_{\text{eff}}, P + S_{\text{eff}}]$ leaves a huge gap at deep SPR (e.g. `SPR = 25`), missing both normal Turn/River pot curvature ($0.5P\text{–}2.5P$) and cash rake-cap kinks (e.g. 3BB cap).

### 2.4 Why 1-Pass Sobolev Loss Must Be Masked on ICM Batches
Because the non-zero-sum envelope theorem has a non-zero opponent coercion term, the 1-pass `dV_O/d[ln(1+s)]` Sobolev target is **only exact on zero-sum ChipEV batches**. During mixed training, enable Sobolev loss **only on the ChipEV replay shard** and `NaN`-mask it on non-zero-sum ICM shards.

---

## 3. Recommended Architecture: `PDRVN015-Tourney`

### 3.1 `v1`: Unified Low-Latency Architecture (ChipEV + ICM + FGS + Satellite + Rake Cap)

Estimated overhead over `PDRVN014`: **`< +15K` parameters**, **`< +2%` inference latency** (zero extra ops inside the per-combo `linear_batch16` hot loop).

1. **Complete Upstream Decoupling via `LeafUtilityCurve`**:
   - Never pass `other_stacks` or `payouts` into the ValueNet.
   - At tree-build time, precompute a `LeafUtilityCurve` per distinct leaf pot $P_{\text{leaf}}$ (`< 20 µs`, zero `O(N 2^N)` ICM DP calls inside CFR iterations).
   - Swapping upstream utility models (**Malmuth-Harville → FGS-1/2 → Mystery Bounty → Cash Rake Cap**) requires **zero retraining** of the ValueNet.
2. **Per-Player Pot-Local Normalized Coordinates**:
   For each player $p \in \{O, I\}$, normalize leaf utility so `Fold = 0` and `Win P_leaf uncontested = 1` with local marginal width $\Delta U_p^{\text{pot}} := U_p(\text{Win } P_{\text{leaf}}) - U_p(\text{Fold } P_{\text{leaf}}) > 0$ (add a tiny $10^{-6}$ ChipEV tiebreaker in `IcmConfig` to prevent $\Delta U_p^{\text{pot}} = 0$ singularities on locked satellite seats):
   $$\tilde{u}_p(\xi) := \frac{U_p(\text{net chip share } \xi P_{\text{leaf}}) - U_p^{\text{fold}}}{\Delta U_p^{\text{pot}}}, \qquad \xi \in [-s,\; 1+s].$$
   In zero-rake ChipEV, $\tilde{u}_p(\xi) \equiv \xi$, matching `PDRVN014`'s `[0, 1+s]` convention bit-for-bit.
3. **Dual-Scale Dimensionless Risk-Curvature Wedge $\kappa_p \in \mathbb{R}^{11}$**:
   Encode deviation from the ChipEV line:
   $$\kappa_p(f) := \frac{\tilde{u}_p(\xi(f)) - \xi_{\text{chip}}(f)}{\max(|\xi_{\text{chip}}(f)|, 0.5)}$$
   at **5 pot anchors** ($\{-1.0P, -0.5P, \text{Tie}(0.5P), +1.5P, +2.5P\}$) + **5 stack-ratio anchors** ($\{-0.25 S_{\text{eff}}, -0.50 S_{\text{eff}}, -1.00 S_{\text{eff}}, +0.50 S_{\text{eff}}, +1.00 S_{\text{eff}}\}$) + $\ln \text{BF}_{\text{eff},p}$.
   - **Zero-Curvature Identity**: In zero-rake ChipEV, $\kappa_O \equiv \mathbf{0}, \kappa_I \equiv \mathbf{0}$ at all SPRs.
4. **Warm-Start from `V14u` + Zero-Init Role-Ordered Modulation**:
   - Initialize backbone weights from universal ChipEV `V14u`.
   - Concatenate zero-init columns for $[\kappa_O, \kappa_I, w_O - w_I]$ (23 dims) into `g_in`.
   - Split existing `c1_block.ada` / `c2_block.ada` modulation into Role-Ordered streams (`OOP` reads $[\kappa_O, \kappa_I]$, `IP` reads $[\kappa_I, \kappa_O]$) via zero-init linear delta, and add a zero-init risk embedding to the `2×16 = 32` Dominance bin tokens.
   - **Exact `SPR = 0` Tie Baseline**: Using `FlopAllInMatrix`'s existing `tie_oop`, set
     $$\tilde{u}_{p,i}^{(0)} = \text{eq}_i + p_{\text{tie},i}\big(\tilde{u}_p(0.5) - 0.5\big)$$
     for exact zero error at `SPR = 0` under concave ICM or PKO.
5. **KKT Scale-Weighted Bystander Conservation Projection (`proj_tourney_cons`)**:
   With marginal weights $w_O := \frac{\Delta U_O^{\text{pot}}}{\Delta U_O^{\text{pot}} + \Delta U_I^{\text{pot}}}$, $w_I := 1 - w_O$, predict the post-attention range-pooled bystander tax $\hat{\tau}(s) = \frac{s}{s + c_\tau}\text{MLP}_\tau(\text{pool\_ctx}, \kappa_O, \kappa_I)$ and solve the $L_2$ minimum-distortion KKT projection onto $w_O \mathbb{E}[\tilde{u}_O] + w_I \mathbb{E}[\tilde{u}_I] = C_{\text{leaf0}} - \hat{\tau}(s)$:
   $$u_{O,i} = \text{clamp}\big(\hat{u}_{O,i} - \lambda\,w_O,\; \tilde{u}_O(-s),\; \tilde{u}_O(1+s)\big), \qquad u_{I,j} = \text{clamp}\big(\hat{u}_{I,j} - \lambda\,w_I,\; \tilde{u}_I(-s),\; \tilde{u}_I(1+s)\big).$$
   - In ChipEV ($w_O = w_I = 0.5, \hat{\tau} = 0, C_{\text{leaf0}} = 0.5$), this reduces **identically** to `proj_zs`.
   - In Satellites ($w_O = 10^{-3}, w_I = 0.999$), the locked stack shift automatically attenuates by $10^{-3}$ while preserving exact prize-pool conservation $U_O + U_I + U_B = 1$.

### 3.2 `v1` Training Data Mixture (Single-Pass FT over `V14u`)
- **30%** `V14u` ChipEV replay (**Sobolev loss ON**)
- **35%** 3–9-max ICM / FGS curves (symmetric high-BF `[Med vs Med]` + asymmetric `[CL vs Med]`, `[CL vs Short]`; Sobolev masked `NaN`)
- **15%** Extreme satellite curves ($\text{BF} \in [2.5, 12.0]$, near-lock vs bubble)
- **10%** Cash Rake Cap curves (5% with 1BB–4BB caps)
- **10%** MTT position-asymmetric HU ranges (`UTG 14% vs BB 42%`, `CO vs BB`, `HJ vs BTN`, dead-money ante pots)

### 3.3 `v2` Extensions: PKO Coupled KO-Prob Head & FGS Precompiler
1. **1-Channel Coupled PKO Knockout-Probability Head**:
   Add a single per-combo head predicting conditional knockout probability $\hat{q}_{\text{KO},i} \in [0, p_{\text{win},i}]$ (and bust probability $\hat{q}_{\text{bust},j}$ on the covered player, coupled by 1-scalar range-mean conservation) multiplied by the analytical bounty step $\kappa_O^{\text{KO}}$:
   $$\hat{u}_{O,i}^{\text{v2}} = \hat{u}_{O,i}^{\text{smooth}} + \hat{q}_{\text{KO},i}\,\kappa_O^{\text{KO}}.$$
   Ground-truth $q_{\text{KO},i}^*$ is emitted directly by CFR at zero extra cost, handling PKO / Mystery Bounty discontinuities with zero bin-discretization error.
2. **Progressive Self-Bounty Valuation**:
   In PKO, the half added to the hero's own bounty $\Delta B_{\text{prog}}$ is retained only with survival/win probability $\approx S_{\text{end}} / S_{\text{total}}$, giving effective bounty value $\Delta B_{\text{instant}} + \frac{S_{\text{end}}}{S_{\text{total}}} \Delta B_{\text{prog}}$.
3. **FGS (Future Game Simulation) → `LeafUtilityCurve` Precompiler**:
   At hand start, run depth-1..2 blind+BB-ante lookahead FGS (`< 2 ms`) into a 1D utility spline feeding `LeafUtilityCurve`.

---

## 4. Critical Tournament Solver Guardrails & Priority Order

1. **[P0 — Must Guard Immediately] Disable `Maxmargin` Safe Subgame Gadget under ICM**:
   `Maxmargin` (`crates/pokedr-core/src/node_cfr.rs`) relies strictly on zero-sum duality ($U_{\text{Hero}} = -U_{\text{Villain}}$). Under asymmetric ICM, it solves a corrupted game. Enforce an explicit `icm.is_some()` guard and always use **Street-Anchored Solving** in ICM mode.
2. **[P0] Non-Zero-Sum DCFR+ Convergence Filter (`NashConv`)**:
   General-sum DCFR+ guarantees CCE rather than unique Nash. During exact ICM dataset generation, filter samples by per-player independent BR gap `nash_conv / pot < 0.005` and fix deterministic uniform initial strategies for equilibrium-selection consistency.
3. **[P1] Smart Dependency Order (Avoid Redundant ReBeL Loops)**:
   - Step 1: Finish Universal ChipEV `V14u` (10BB–200BB).
   - Step 2: Build **Stack/ICM-Adaptive Bet-Sizing & Online Size Selection** + **P0 `Maxmargin` ICM Guard** (generic over `LeafValueEvaluator` + `LeafUtilityCurve`, works immediately on ChipEV and later on ICM).
   - Step 3: Build **6–9-max Preflop Range Solver** (extending `icm_preflop.rs` with Open/Call/3B/4B/Squeeze, HU flop leaves via `PDRPFVN2`, exact 2/3-way all-in ICM) to generate real MTT position-asymmetric ranges (`UTG/HJ/CO/BTN/SB/BB`).
   - Step 4: Train **`PDRVN015-Tourney`** in **one clean FT pass** using `V14u` replay + real 6-max position ranges + tournament sizing trees + ICM/FGS/Satellite/Rake curves, then plug directly back into Steps 2 & 3.
4. **[P1] FGS Precompiler** before multiway postflop (85%+ of MTT postflop pots are HU).

---

## 5. Mandatory Falsification Gates Before Scaling `v1` Data Generation

1. **Zero-Curvature Identity Gate**: With $\kappa_O = \kappa_I = \mathbf{0}$, `PDRVN015` matches `V14u` across all combos and SPRs with `max_err < 1e-6`.
2. **Satellite Lock Gate** (`[90BB, 12BB, 10BB, 8BB]`, 3 seats): `proj_tourney_cons` preserves the 90BB stack's pot-normalized EV ordering and achieves Flop EV loss `< 0.5% pot` vs exact Turn/River ICM (`DepthLimit::None`).
3. **Bubble Coercion Symmetry Gate** (`[50, 30, 20]`, payouts `[0.65, 0.35]`): Swapping `(OOP=50 CL, IP=30 Med)` vs `(OOP=30 Med, IP=50 CL)` on identical board/ranges/30BB effective stack shifts bet/raise frequencies and EV shares asymmetrically in lockstep with exact 49×48 ICM ground truth.
