#!/usr/bin/env bash
# Evaluate a PelicanVLA-0.7 checkpoint on LIBERO with `lerobot-eval`.
#
#   bash 04_eval_libero.sh <checkpoint dir> [suites] [episodes per task]
#
#   # smoke test: one task of libero_spatial, 2 episodes
#   TASK_IDS='[0]' bash 04_eval_libero.sh .../checkpoints/000050/pretrained_model libero_spatial 2
#   # full benchmark on the 40k checkpoint
#   bash 04_eval_libero.sh .../checkpoints/040000/pretrained_model
#
# <checkpoint dir> is a `pretrained_model` directory (config, weights and processors).
#
# Variables: TASK_IDS (JSON list, default all tasks), EVAL_BATCH_SIZE (parallel envs, default 1),
# N_ACTION_STEPS (actions executed per predicted 50-step chunk, default 10), GPU (default 0),
# EVAL_OUTPUT_DIR, SEED.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "${REPO_ROOT}"

if [[ ! -f "${LIBERO_HOME}/config.yaml" || ! -d "${LIBERO_HOME}/assets/scenes" ]]; then
  echo "ERROR: LIBERO is not set up under ${LIBERO_HOME}; run 00_setup_libero_env.sh first." >&2
  exit 1
fi

CKPT="${1:?usage: 04_eval_libero.sh <checkpoint pretrained_model dir> [suites] [episodes per task]}"
SUITES="${2:-libero_spatial,libero_object,libero_goal,libero_10}"
N_EPISODES="${3:-10}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
N_ACTION_STEPS="${N_ACTION_STEPS:-10}"
GPU="${GPU:-0}"
# <run>/checkpoints/<step>/pretrained_model -> <run>/eval_<step>_<time>
STEP_DIR="$(dirname "${CKPT%/}")"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-$(dirname "$(dirname "${STEP_DIR}")")/eval_$(basename "${STEP_DIR}")_$(date +%m%d_%H%M%S)}"

# A checkpoint written by an older revision of the policy can carry config fields the current
# config class no longer has (e.g. `empty_cameras`), which makes `from_pretrained` fail. Evaluate
# through a view of the checkpoint directory: symlinks to every file plus a config.json without the
# unknown fields. The original checkpoint is not touched.
CKPT_VIEW="${EVAL_OUTPUT_DIR}/checkpoint_view"
mkdir -p "${CKPT_VIEW}"
python - "${CKPT}" "${CKPT_VIEW}" <<'PY'
import dataclasses, json, sys
from pathlib import Path

from lerobot.policies.pelicanvla_07 import PelicanVLA07Config

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
fields = {f.name for f in dataclasses.fields(PelicanVLA07Config)} | {"type"}
for item in src.iterdir():
    if item.name != "config.json":
        link = dst / item.name
        if not link.exists():
            link.symlink_to(item.resolve())
config = json.loads((src / "config.json").read_text())
dropped = sorted(set(config) - fields)
if dropped:
    print(f"checkpoint config has fields unknown to the current policy, ignoring: {dropped}")
(dst / "config.json").write_text(json.dumps({k: v for k, v in config.items() if k in fields}, indent=4))
PY
CKPT="${CKPT_VIEW}"

EXTRA=()
if [[ -n "${TASK_IDS:-}" ]]; then
  EXTRA+=("--env.task_ids=${TASK_IDS}")
fi

CUDA_VISIBLE_DEVICES="${GPU}" lerobot-eval \
  --policy.path="${CKPT}" \
  --policy.device=cuda \
  --policy.n_action_steps="${N_ACTION_STEPS}" \
  --env.type=libero \
  --env.task="${SUITES}" \
  --env.observation_height=256 \
  --env.observation_width=256 \
  "${EXTRA[@]}" \
  --eval.batch_size="${EVAL_BATCH_SIZE}" \
  --eval.n_episodes="${N_EPISODES}" \
  --seed="${SEED}" \
  --output_dir="${EVAL_OUTPUT_DIR}"
