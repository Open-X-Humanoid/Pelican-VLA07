#!/usr/bin/env bash
# Shared settings for the PelicanVLA-0.7 LIBERO test scripts. Every variable can be overridden from
# the shell, e.g. `BATCH_SIZE=16 bash 03_train_8gpu.sh`. Source this file; do not run it.

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${TEST_DIR}/../../.." && pwd)"

# --- inputs -------------------------------------------------------------------------------------
# LeRobot v3 LIBERO dataset (raw keys: image, wrist_image, state, actions). Required for training.
export LIBERO_DATASET_ROOT="${LIBERO_DATASET_ROOT:-}"
export LIBERO_DATASET_REPO_ID="${LIBERO_DATASET_REPO_ID:-local/libero}"
# Original-format PelicanVLA-0.7 pretrained checkpoint (360k steps). Required for training.
export PELICAN_ORIGINAL_CKPT="${PELICAN_ORIGINAL_CKPT:-}"
# Qwen3.5-2B hub id or local snapshot (tokenizer, image processor, VLM config). Written into the
# policy config.
export QWEN_PATH="${QWEN_PATH:-Qwen/Qwen3.5-2B}"

# --- outputs ------------------------------------------------------------------------------------
export OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/pelicanvla_07_libero}"
mkdir -p "${OUTPUT_ROOT}"
export LIBERO_BASE="${LIBERO_BASE:-${OUTPUT_ROOT}/pelicanvla_07_libero_base}"

# --- training -----------------------------------------------------------------------------------
export NUM_GPUS="${NUM_GPUS:-8}"
export BATCH_SIZE="${BATCH_SIZE:-32}"            # per GPU
export STEPS="${STEPS:-40000}"
export SAVE_FREQ="${SAVE_FREQ:-20000}"
export LOG_FREQ="${LOG_FREQ:-50}"
export NUM_WORKERS="${NUM_WORKERS:-8}"
export SEED="${SEED:-42}"
export LR="${LR:-5e-5}"
export DECAY_LR="${DECAY_LR:-5e-6}"
export WARMUP_STEPS="${WARMUP_STEPS:-1000}"

# --- evaluation ---------------------------------------------------------------------------------
# LIBERO's config.yaml and asset bundle. Kept off $HOME: on some containers $HOME is reset on restart,
# which makes `import libero` fall back to an interactive prompt and crash a non-interactive eval.
export LIBERO_HOME="${LIBERO_HOME:-${REPO_ROOT}/outputs/libero_home}"
export LIBERO_CONFIG_PATH="${LIBERO_HOME}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

# Dataset keys -> policy keys (the LIBERO env already emits the policy-side names).
export RENAME_MAP='{"image":"observation.images.image","wrist_image":"observation.images.image2","state":"observation.state","actions":"action"}'

# A PYTHONPATH pointing at another lerobot checkout would shadow this repo.
unset PYTHONPATH
# On a machine without Hub access, set HF_HUB_OFFLINE=1 and point QWEN_PATH at a local snapshot.
export TOKENIZERS_PARALLELISM=false

# Fails with a hint when a required input is not set: `require_vars VAR ...`.
require_vars() {
  local name
  for name in "$@"; do
    if [[ -z "${!name:-}" ]]; then
      echo "ERROR: set ${name} (see examples/pelicanvla_07/libero/README.md)." >&2
      return 1
    fi
  done
}

# Run python entry points from this repo's environment.
if [[ ! -x "${LEROBOT_BIN:-/nonexistent}/lerobot-train" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/lerobot-train" ]]; then
    export LEROBOT_BIN="${REPO_ROOT}/.venv/bin"
  else
    export LEROBOT_BIN="$(dirname "$(command -v lerobot-train)")"
  fi
fi
export PATH="${LEROBOT_BIN}:${PATH}"

# The test must exercise THIS checkout. A virtualenv copied from another machine or user keeps an
# editable install (and console-script shebangs) pointing at the original source tree; re-point it
# with `uv pip install -e . --no-deps` if this check fails.
_LEROBOT_FILE="$(python -c 'import lerobot; print(lerobot.__file__)' 2>/dev/null || true)"
if [[ "${_LEROBOT_FILE}" != "${REPO_ROOT}/src/"* ]]; then
  echo "ERROR: 'import lerobot' resolves to '${_LEROBOT_FILE}', not ${REPO_ROOT}/src." >&2
  echo "       Run: uv pip install --python ${REPO_ROOT}/.venv/bin/python -e ${REPO_ROOT} --no-deps" >&2
  return 1 2>/dev/null || exit 1
fi
unset _LEROBOT_FILE
