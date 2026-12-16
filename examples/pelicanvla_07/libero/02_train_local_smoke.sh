#!/usr/bin/env bash
# Single-GPU smoke test of PelicanVLA-0.7 fine-tuning on LIBERO: a few steps, two checkpoints.
#
#   bash 02_train_local_smoke.sh
#   SMOKE_STEPS=500 SMOKE_SAVE_FREQ=250 SMOKE_BATCH_SIZE=16 bash 02_train_local_smoke.sh   # longer run
#
# Output: ${OUTPUT_ROOT}/pelicanvla_07_libero_smoke/checkpoints/<step>/pretrained_model
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
require_vars LIBERO_DATASET_ROOT PELICAN_ORIGINAL_CKPT
cd "${REPO_ROOT}"

STEPS="${SMOKE_STEPS:-50}"
SAVE_FREQ="${SMOKE_SAVE_FREQ:-25}"
BATCH_SIZE="${SMOKE_BATCH_SIZE:-16}"
OUTPUT_DIR="${SMOKE_OUTPUT_DIR:-${OUTPUT_ROOT}/pelicanvla_07_libero_smoke}"
GPU="${GPU:-0}"

python "${TEST_DIR}/01_prepare_libero_base.py" \
  --src "${PELICAN_ORIGINAL_CKPT}" --dst "${LIBERO_BASE}" --vlm "${QWEN_PATH}"

rm -rf "${OUTPUT_DIR}"
CUDA_VISIBLE_DEVICES="${GPU}" lerobot-train \
  --policy.path="${LIBERO_BASE}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.gradient_checkpointing=true \
  --policy.optimizer_lr="${LR}" \
  --policy.scheduler_warmup_steps=10 \
  --policy.scheduler_decay_steps="${STEPS}" \
  --policy.scheduler_decay_lr="${DECAY_LR}" \
  --dataset.repo_id="${LIBERO_DATASET_REPO_ID}" \
  --dataset.root="${LIBERO_DATASET_ROOT}" \
  --rename_map="${RENAME_MAP}" \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --log_freq=5 \
  --num_workers="${NUM_WORKERS}" \
  --seed="${SEED}" \
  --output_dir="${OUTPUT_DIR}" \
  --wandb.enable=false
