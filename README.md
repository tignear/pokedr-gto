# pokedr-gto

Real-time game-theoretic (GTO / ICM / FGS / Capped Rake) poker solver, continuous bet-sizing agent, hand-history batch reviewer, and agent-native **Coaching MCP server** written in Rust. Supports **Ten-Four (T4)**, **PokerStars**, **GGPoker**, **KKPoker**, and **Poker Chase** out of the box.

Prebuilt release binaries (`pokedr-mcp` and `pokedr-cli`) ship with all 7 certified neural models **embedded directly inside the executable**—no external model downloads, Python runtime, or GPU required.

---

## Quick Start (Prebuilt Binaries)

Download the archive for your OS from [GitHub Releases](https://github.com/tignear/pokedr-gto/releases):

- **Linux (`x86_64`)**: `pokedr-vX.Y.Z-linux-x86_64.tar.gz`
- **macOS (Apple Silicon `arm64`)**: `pokedr-vX.Y.Z-macos-arm64.tar.gz`
- **Windows (`x86_64`)**: `pokedr-vX.Y.Z-windows-x86_64.zip`

Extract the archive anywhere (e.g. `~/.local/bin/`):

```bash
tar -xzf pokedr-v0.2.0-linux-x86_64.tar.gz
./pokedr-v0.2.0-linux-x86_64/pokedr-mcp --version
./pokedr-v0.2.0-linux-x86_64/pokedr-cli --version
```

> **macOS note:** If Gatekeeper blocks an unsigned binary downloaded from the browser, run `xattr -d com.apple.quarantine ./pokedr-mcp ./pokedr-cli`.

---

## Connect to an LLM via MCP

Both `pokedr-mcp` and `pokedr-cli mcp` speak standard newline-delimited JSON-RPC 2.0 MCP over `stdio`. They respond immediately to `initialize` / `tools/list` while warming up the embedded neural models in the background (~1–2s).

### Claude Code

```bash
claude mcp add pokedr-coach -- /path/to/pokedr-mcp
```

### Claude Desktop / MCP JSON Configuration

```json
{
  "mcpServers": {
    "pokedr-coach": {
      "command": "/path/to/pokedr-mcp"
    }
  }
}
```

Or using the unified CLI binary:

```json
{
  "mcpServers": {
    "pokedr-coach": {
      "command": "/path/to/pokedr-cli",
      "args": ["mcp"]
    }
  }
}
```

### MCP Tools & Resources

| Tool / Resource | Purpose |
|---|---|
| `coach_status` | Server readiness, model inventory (`embedded:...` or custom paths), thread count, DB path |
| `coach_analyze` | Solve a 2–9-max preflop (including 3-way flops when `preflop_3way_v1.pdrpf3w` is available) or HU / 3-way postflop spot across Cash/Fast-Fold (`t4_normal`, `t4_expert`, `cash_nl50`, `cash_nl500`, `gg_nl50`, `chipev`) or ICM/FGS tournaments (`legend_base`, `legend_season`, custom payouts) |
| `coach_compare` | Side-by-side EV/strategy diff between two configurations (e.g. `t4_normal` vs `t4_expert` vs `chipev`, `legend_base` vs `legend_season`, `max_flop_players: 2` vs `3`, or baseline vs node-locked villain) |
| `coach_inspect` | Zero-cost drill-down into cached solve trees (child nodes, neighbor hands, range summaries) |
| `coach_import_hh` | Import and batch-review hand histories (Ten-Four / PokerStars / GGPoker / KKPoker text or `.txt` files/dirs) across Preflop/Flop/Turn/River (including 3-way spots when 3-way models are loaded) with EV loss summary & optional SQLite leak logging |
| `coach_spot_gen` | Generate high-ICM-divergence training spots filtered by stage/street/leak tags |
| `coach_record_attempt` | Log user answers & EV loss into local SQLite (`coach.db`) |
| `coach_leak_report` | Aggregate historical EV loss and top recurring leaks by tag |
| `coach_play_start` | Start an interactive full-hand sparring session against the GTO / exploitative solver |
| `coach_play_step` | Submit hero action in an active sparring hand and receive villain response + instant EV feedback |
| `pokedr://presets/all` | Full catalog of Cash/Fast-Fold (`t4_normal` 5%/4bb, `t4_expert` 5%/0.6bb, `cash_nl50`, `cash_nl500`, `gg_nl50`, `chipev`) and Tournament/SNG presets |
| `pokedr://presets/poker-chase` | Pure structured JSON data for Poker Chase Legend Match (`legend_base` / `legend_season`) payouts, Lv1–16 blinds/antes, and equal-stack BF table |
| `pokedr://user/leaks` | Aggregated EV loss statistics across recorded coaching attempts |

---

## CLI Usage

```bash
# Start the MCP server via pokedr-cli
pokedr-cli mcp

# Batch-review Ten-Four / PokerStars / GGPoker / KKPoker hand histories (file, directory, or stdin!)
pokedr-cli review-hh ./hands.txt --preset t4_normal --precision standard
cat hands.txt | pokedr-cli review-hh --preset t4_expert --record

# Run the real-time HUNL / ICM JSON-over-stdio playing agent (uses embedded models automatically)
pokedr-cli agent-stdio --mode fast

# Solve a fixed flop spot directly with full-range DCFR+
pokedr-cli solve-flop As8c3d --pot 600 --effective-stack 3000 --iterations 128
```

### Overriding Embedded Models or Storage

Embedded models are used automatically whenever no override is provided. Any individual model or the SQLite DB path can still be overridden via CLI flags (`--pfvn`, `--pfvn-3w`, `--flop-vnet`, `--mw-flop-vnet`, `--flop-critic`, `--turn-critic`, `--safe-turn-vnet`, `--safe-river-vnet`, `--db`) or environment variables:

- `POKEDR_COACH_DB` (default: `$XDG_DATA_HOME/pokedr-coach/coach.db`, `~/.local/share/pokedr-coach/coach.db`, or `%LOCALAPPDATA%\pokedr-coach\coach.db` on Windows)
- `POKEDR_COACH_PFVN`, `POKEDR_COACH_PFVN_3W`, `POKEDR_COACH_FLOP_VNET`, `POKEDR_COACH_MW_FLOP_VNET`, `POKEDR_COACH_FLOP_CRITIC`, `POKEDR_COACH_TURN_CRITIC`, `POKEDR_COACH_SAFE_TURN_VNET`, `POKEDR_COACH_SAFE_RIVER_VNET`

---

## Embedded Certified Model Stack (`~13.5 MiB` core + optional 3-way)

Release binaries embed the following certified models (also available standalone as `pokedr-models-vX.Y.Z.tar.gz` in GitHub Releases):

| Component | Artifact | Role |
|---|---|---|
| Preflop Continuation Net | `preflop_flop_avg_v3_icm_gen3.pdrpfvn` | 6-Max MTT / ICM / ChipEV 1,755-Flop averaged preflop ValueNet |
| 3-Way Preflop Continuation Net *(optional)* | `preflop_3way_v1.pdrpf3w` | 3-way flop continuation ValueNet enabling `Flop3` leaves (`max_flop_players=3`) |
| Flop-End ValueNet | `flop_end_v161_gen1_opt.pdrvn` | Continuous-sizing + ICM-aware Flop-End `SmoothSprSobolevNet` |
| 3-Way Flop-End ValueNet *(optional)* | `mw_flop_end_v1.pdrmwf` | 3-way Flop-End ValueNet for `V161HuFlopBridge` 3-way postflop solving |
| Flop Sizing Critic | `flop_critic_v35_icm.pdrcr2` | Braess-free `v3.5` Two-Tower Flop continuous bet-sizing Critic (`~1.5 ms`) |
| Turn Sizing Critic | `turn_critic_v35_icm.pdrcr2` | Braess-free `v3.5` Two-Tower Turn continuous bet-sizing Critic (`max_raises=2`) |
| Turn Safe ValueNet | `turn_root_v9_cont_c48_r2.pdrvn` | Turn-root Safe Nested Re-Solving `v_alt` boundary net |
| River Safe ValueNet | `river_v6_r2_100k_c48.pdrvn` | River-root Safe Nested Re-Solving cold-path boundary net |
| 200BB Preflop Blueprint | `preflop_200bb_pdrpf3_v5b.pdrpf` | 200BB HUNL multi-sizing Nash preflop blueprint |

> Placing `preflop_3way_v1.pdrpf3w` and/or `mw_flop_end_v1.pdrmwf` (or their `_bf16`/`_int8` quantized variants) in `work/models/` automatically enables 3-way preflop and 3-way postflop solving at runtime (and embeds them when building with `--features embed-models`).

---

## Building from Source

Requires Rust `nightly` (automatically picked up via `rust-toolchain.toml`).

### Standard build (loads models from disk / `work/models`)

```bash
cargo build --release --bin pokedr-mcp --bin pokedr-cli
```

### Standalone build with embedded models

Download and extract `pokedr-models-v0.2.0.tar.gz` from GitHub Releases into `work/models/`:

```bash
mkdir -p work/models
tar -xzf pokedr-models-v0.2.0.tar.gz -C work/models
POKEDR_EMBED_MODELS_DIR="$PWD/work/models" \
  cargo build --release --features pokedr-cli/embed-models --bin pokedr-mcp --bin pokedr-cli
```

---

## Documentation

- [SYSTEM_CARD.md](SYSTEM_CARD.md) — 200BB HUNL core architecture & ValueNet inductive biases
- [docs/SYSTEM_CARD_CONTINUOUS_SIZING.md](docs/SYSTEM_CARD_CONTINUOUS_SIZING.md) — Continuous bet-sizing ACM-DO, Critic `v3.5`, ICM/FGS-1, and non-circular benchmarks
