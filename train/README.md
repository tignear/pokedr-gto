# Pokedr SOTA Value Network Training (Blackwell PRO 6000)

This directory contains the PyTorch CUDA training pipeline for bottom-up
Counterfactual Value Networks (`.pdrvn`), designed to train on an **NVIDIA RTX PRO 6000 Blackwell (96GB)**
and run sub-millisecond inference on your local **Ryzen 7 9800X3D** in pure Rust (`pokedr-agent`).

## Architecture & Mathematical Invariants

- **Input (`2709` dims)**: `board_onehot[52] || oop_range_norm[1326] || ip_range_norm[1326] || meta[5]`
  (`log1p(SPR)/4`, `pot/(pot + 2*eff_stack)`, street one-hot).
- **Target (`2652` dims)**: Conditional pot-fraction EV per non-blocked opponent mass
  (`CFV_root[h] / (pot * opp_non_blocked_reach[h])`) for all 1326 OOP and 1326 IP combos.
  Factoring out exact blocker mass `m_opp(h)` lets the network focus purely on strategic EV/pot.
- **Model**: Pre-LayerNorm Residual MLP (`hidden=1024, blocks=6`, ~12.8M params, ~50 MB `.pdrvn`),
  trained in BF16 with **exact 24-way suit-isomorphism GPU data augmentation** (24x effective dataset size)
  and reach/blocker-weighted Huber + zero-sum consistency loss.
- **Inference**: Loaded natively in Rust (`crates/pokedr-agent/src/value_net.rs`) with zero C++/ONNX runtime
  dependencies and structural DeepStack zero-sum projection so CFR never diverges.

## Quickstart on Blackwell PRO 6000

```bash
pip install -r train/requirements.txt

# One-shot bottom-up training (default: 200k river + 200k turn exact samples; scale up to 1M-2M for SOTA)
RIVER_SAMPLES=1000000 TURN_SAMPLES=500000 EPOCHS=40 BATCH_SIZE=4096 \
  bash train/run_blackwell_pipeline.sh
```

> Throughput reference: On a 9800X3D (16 threads), `pokedr-cli generate-dataset --street river`
> generates **~778 exact DCFR+ river samples/sec** (~2.8M samples/hour, ~21 GB per 1M samples).

## Bringing Models Back to Local Inference PC

Copy only the two compact `.pdrvn` files (~50 MB each) to `work/models/` on your local PC, then evaluate:

```bash
python3 scripts/slumbot_eval.py \
  --hands 2000 --workers 4 --mode fast \
  --turn-vnet work/models/turn_vnet.pdrvn \
  --flop-vnet work/models/flop_vnet.pdrvn \
  --hand-log work/slumbot_vnet_2000.jsonl
```
