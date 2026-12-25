#!/usr/bin/env bash
set -euo pipefail

# End-to-end SOTA bottom-up Value Network training pipeline for NVIDIA RTX PRO 6000 Blackwell (96GB).
# Run from the repository root on the Blackwell training machine.
#
# Stage 1: Generate exact River CFV dataset -> train Turn->River Value Net (`turn_vnet.pdrvn`)
# Stage 2: Generate Turn CFV dataset (using `turn_vnet.pdrvn` at river leaves) -> train Flop->Turn Value Net (`flop_vnet.pdrvn`)
# Stage 3: Copy `work/models/{turn,flop}_vnet.pdrvn` back to your local inference PC!

CARGO="${CARGO:-cargo}"
RIVER_SAMPLES="${RIVER_SAMPLES:-200000}"
TURN_SAMPLES="${TURN_SAMPLES:-200000}"
RIVER_ITERS="${RIVER_ITERS:-128}"
TURN_ITERS="${TURN_ITERS:-64}"
HIDDEN_DIM="${HIDDEN_DIM:-1024}"
BLOCKS="${BLOCKS:-6}"
EPOCHS="${EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
OUT_DIR="${OUT_DIR:-work/blackwell_run}"

mkdir -p "${OUT_DIR}/data" "${OUT_DIR}/models"

echo "=== 0. Build release pokedr-cli ==="
RUSTFLAGS="-C target-cpu=native" ${CARGO} build --release -p pokedr-cli

echo "=== 1. Generate exact River CFV dataset (${RIVER_SAMPLES} samples) ==="
./target/release/pokedr-cli generate-dataset \
  --street river \
  --samples "${RIVER_SAMPLES}" \
  --iterations "${RIVER_ITERS}" \
  --seed 202601 \
  --out "${OUT_DIR}/data/river_${RIVER_SAMPLES}.pdrds" \
  --log-interval 5000

echo "=== 2. Train Turn->River Value Network on Blackwell (BF16 + 24x suit aug) ==="
python3 train/train_value_net.py \
  --dataset "${OUT_DIR}/data/river_${RIVER_SAMPLES}.pdrds" \
  --out "${OUT_DIR}/models/turn_vnet.pdrvn" \
  --hidden-dim "${HIDDEN_DIM}" \
  --blocks "${BLOCKS}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --compile

echo "=== 3. Generate Turn CFV dataset using Turn->River Value Net (${TURN_SAMPLES} samples) ==="
./target/release/pokedr-cli generate-dataset \
  --street turn \
  --samples "${TURN_SAMPLES}" \
  --iterations "${TURN_ITERS}" \
  --seed 202602 \
  --turn-vnet "${OUT_DIR}/models/turn_vnet.pdrvn" \
  --out "${OUT_DIR}/data/turn_${TURN_SAMPLES}.pdrds" \
  --log-interval 5000

echo "=== 4. Train Flop->Turn Value Network on Blackwell (BF16 + 24x suit aug) ==="
python3 train/train_value_net.py \
  --dataset "${OUT_DIR}/data/turn_${TURN_SAMPLES}.pdrds" \
  --out "${OUT_DIR}/models/flop_vnet.pdrvn" \
  --hidden-dim "${HIDDEN_DIM}" \
  --blocks "${BLOCKS}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --compile

echo "=== DONE! Bring these two lightweight files back to your local 9800X3D PC ==="
ls -lh "${OUT_DIR}/models/turn_vnet.pdrvn" "${OUT_DIR}/models/flop_vnet.pdrvn"
