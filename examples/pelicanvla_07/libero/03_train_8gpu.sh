#!/usr/bin/env bash
# Fine-tune PelicanVLA-0.7 (360k pretrain) on LIBERO: 40k steps, a checkpoint every 20k, 8 GPUs (DDP).
#
#   bash 03_train_8gpu.sh                         # one node, 8 GPUs
#   BATCH_SIZE=24 bash 03_train_8gpu.sh           # per-GPU batch size (global = BATCH_SIZE * GPUs)
#   RESUME=1 bash 03_train_8gpu.sh                # continue from <output>/checkpoints/last
#
# Several nodes: run the same command on every node with
#   NNODES=<n> NODE_RANK=<0..n-1> MASTER_ADDR=<ip of node 0> MASTER_PORT=29500 bash 03_train_8gpu.sh
#
# Checkpoints: ${OUTPUT_DIR}/checkpoints/020000 and 040000 (each ~15 GB with optimizer state;
# `last` links to the newest). Evaluate with 04_eval_libero.sh.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
require_vars LIBERO_DATASET_ROOT PELICAN_ORIGINAL_CKPT
cd "${REPO_ROOT}"

OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/pelicanvla_07_libero_ft${STEPS}}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

# Converts the original checkpoint once (needs the Qwen3.5 snapshot, no GPU). With several nodes
# only node 0 writes; the others wait for the files, so point LIBERO_BASE at a shared filesystem.
if [[ "${NODE_RANK}" == "0" ]]; then
  python "${TEST_DIR}/01_prepare_libero_base.py" \
    --src "${PELICAN_ORIGINAL_CKPT}" --dst "${LIBERO_BASE}" --vlm "${QWEN_PATH}"
else
  until [[ -f "${LIBERO_BASE}/policy_postprocessor.json" ]]; do sleep 10; done
fi

if [[ "${RESUME:-0}" == "1" ]]; then
  TRAIN_ARGS=(--config_path="${OUTPUT_DIR}/checkpoints/last/pretrained_model/train_config.json" --resume=true)
else
  TRAIN_ARGS=(
    --policy.path="${LIBERO_BASE}"
    --policy.device=cuda
    --policy.push_to_hub=false
    --policy.gradient_checkpointing=true
    --policy.optimizer_lr="${LR}"
    --policy.scheduler_warmup_steps="${WARMUP_STEPS}"
    --policy.scheduler_decay_steps="${STEPS}"
    --policy.scheduler_decay_lr="${DECAY_LR}"
    --dataset.repo_id="${LIBERO_DATASET_REPO_ID}"
    --dataset.root="${LIBERO_DATASET_ROOT}"
    --rename_map="${RENAME_MAP}"
    --batch_size="${BATCH_SIZE}"
    --steps="${STEPS}"
    --save_freq="${SAVE_FREQ}"
    --log_freq="${LOG_FREQ}"
    --num_workers="${NUM_WORKERS}"
    --seed="${SEED}"
    --output_dir="${OUTPUT_DIR}"
    --wandb.enable="${WANDB_ENABLE:-false}"
  )
fi

# `python -m accelerate...` instead of the `accelerate` script: scripts of a copied virtualenv can
# carry a shebang for another path.
TOTAL_PROCS="$((NUM_GPUS * NNODES))"
LAUNCH_ARGS=()
if (( TOTAL_PROCS > 1 )); then LAUNCH_ARGS+=(--multi_gpu); fi  # accelerate rejects --multi_gpu with 1 process

python -m accelerate.commands.launch \
  "${LAUNCH_ARGS[@]}" \
  --num_machines="${NNODES}" \
  --machine_rank="${NODE_RANK}" \
  --main_process_ip="${MASTER_ADDR}" \
  --main_process_port="${MASTER_PORT}" \
  --num_processes="${TOTAL_PROCS}" \
  --mixed_precision=no \
  "$(command -v lerobot-train)" \
  "${TRAIN_ARGS[@]}"
