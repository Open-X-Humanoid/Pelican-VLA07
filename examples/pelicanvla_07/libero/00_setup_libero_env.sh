#!/usr/bin/env bash
# Install the LIBERO simulator into the lerobot environment and check that it renders.
#
# Notes:
#  * `egl-probe` (pulled in by robomimic) fails to build with a recent cmake. `hf-egl-probe`, which
#    hf-libero depends on directly, provides the same module, so egl-probe is overridden away.
#  * The currently installed versions are pinned as constraints so hf-libero cannot upgrade torch,
#    numpy, protobuf, ... underneath the policy code.
#  * The xet downloader can fail behind Hub mirrors, so it is disabled for the asset download.
#  * If PyPI or the Hugging Face Hub is unreachable, set UV_INDEX_URL / HF_ENDPOINT to a mirror.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "${REPO_ROOT}"

PY="${REPO_ROOT}/.venv/bin/python"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
HF_ENDPOINT_FOR_ASSETS="${HF_ENDPOINT:-https://huggingface.co}"

if ! "${PY}" -c "import libero, robosuite, mujoco" 2>/dev/null; then
  CONSTRAINTS="$(mktemp)"
  OVERRIDE="$(mktemp)"
  uv pip freeze --python "${PY}" | grep -v -E "^-e |lerobot" > "${CONSTRAINTS}"
  echo "egl-probe; python_version < '0'" > "${OVERRIDE}"
  uv pip install --python "${PY}" -c "${CONSTRAINTS}" --override "${OVERRIDE}" hf-libero
fi

# LIBERO asset bundle (meshes, textures). ${LIBERO_HOME}/config.yaml must exist before `import libero`,
# otherwise libero calls input() and hangs.
mkdir -p "${LIBERO_HOME}"
HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_ENDPOINT="${HF_ENDPOINT_FOR_ASSETS}" "${PY}" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download(repo_id="lerobot/libero-assets", repo_type="dataset", local_dir="${LIBERO_HOME}/assets")
EOF

LIBERO_PKG="$("${PY}" -c "import importlib.util, os; s=importlib.util.find_spec('libero'); print(os.path.join(list(s.submodule_search_locations)[0], 'libero'))")"
cat > "${LIBERO_HOME}/config.yaml" <<EOF
assets: ${LIBERO_HOME}/assets
bddl_files: ${LIBERO_PKG}/bddl_files
datasets: ${LIBERO_PKG}/../datasets
init_states: ${LIBERO_PKG}/init_files
EOF
echo "wrote ${LIBERO_HOME}/config.yaml"

# Some arena XMLs are resolved relative to the package (libero/libero/assets), ignoring config.yaml,
# so the package directory must point at the same asset bundle.
ln -sfn "${LIBERO_HOME}/assets" "${LIBERO_PKG}/assets"

# Self-check: build one task through lerobot's own env factory, reset, step, render.
"${PY}" - <<'EOF'
import numpy as np
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env

cfg = LiberoEnv(task="libero_spatial", task_ids=[0], observation_height=256, observation_width=256)
envs = make_env(cfg, n_envs=1)
suite, tasks = next(iter(envs.items()))
env = tasks[0] if isinstance(tasks, dict) else tasks
env = env[0] if isinstance(env, (list, tuple)) else env
obs, _ = env.reset(seed=0)
print("obs keys:", {k: (v.shape if hasattr(v, "shape") else type(v).__name__) for k, v in obs.items()})
obs, reward, terminated, truncated, info = env.step(np.zeros((1, 7), dtype=np.float32))
print("step ok, reward:", reward, "terminated:", terminated)
env.close()
print("LIBERO self-check passed")
EOF
