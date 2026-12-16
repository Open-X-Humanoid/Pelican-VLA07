# PelicanVLA-0.7: data preparation and fine-tuning

[中文版](./README_zh.md)

This guide walks through fine-tuning PelicanVLA-0.7 in LeRobot on your own robot data:

1. converting dual-arm data in the Tianyi 2.5 / RoboMIND layout into a standard LeRobot v3 dataset;
2. getting a LeRobot PelicanVLA-0.7 base checkpoint;
3. a smoke test, single-GPU and multi-GPU training, and resuming.

The running example is a dual-arm clothes-hanging task with three cameras (head, left wrist, right
wrist) at 27 FPS and a 16-d state and action. For the model itself see
[`docs/source/pelicanvla_07.mdx`](../../docs/source/pelicanvla_07.mdx); for fine-tuning and
evaluating on the LIBERO benchmark see [`libero/`](./libero).

## 1. Overview

```text
raw Tianyi / RoboMIND data
  -> merge the arms' state/action, rename cameras, unify the FPS, compute statistics
  -> standard LeRobot v3 dataset
  -> load the PelicanVLA-0.7 360k base checkpoint
  -> fine-tune with lerobot-train
  -> checkpoints/<step>/pretrained_model
```

The commands below use these variables; set them to your own paths:

```bash
export DATASET_ROOT=/path/to/lerobot_data/tianyi_hang_clothes   # LeRobot v3 dataset
export DATASET_REPO_ID=local/tianyi_hang_clothes
export PELICAN_BASE=/path/to/pelicanvla_07_base                 # LeRobot base checkpoint
export OUTPUT_ROOT=./outputs
```

## 2. Environment

```bash
git clone <this repository> lerobot-pelicanvla
cd lerobot-pelicanvla
uv venv --python 3.12 .venv
uv pip install -e ".[pelicanvla_07]"
source .venv/bin/activate
unset PYTHONPATH
```

Check that Python imports this checkout and that CUDA and ffmpeg are available:

```bash
python -c 'import lerobot; print(lerobot.__file__)'   # should be <repo>/src/lerobot/__init__.py
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'
ffmpeg -version && ffprobe -version
```

Training needs CUDA. The data conversion needs `ffmpeg` and `ffprobe`.

If the `.venv` was copied from another directory, its editable install still points there. Re-bind it
to this checkout with:

```bash
uv pip install --python "$PWD/.venv/bin/python" -e "$PWD" --no-deps
```

### Optional CUDA kernels

Qwen3.5's linear-attention layers use `flash-linear-attention` and `causal-conv1d` when they are
installed. Without them the model still runs, on a slower PyTorch fallback that also uses more
memory. Install builds that match your PyTorch and CUDA versions. They are not part of `uv.lock`, so
a later `uv sync` may remove them.

## 3. Data requirements

| Field                  | Requirement                                                                 |
| ---------------------- | --------------------------------------------------------------------------- |
| `observation.images.*` | One or more RGB cameras; this example uses head, left wrist and right wrist |
| `observation.state`    | Robot state vector; 16-d in this example                                    |
| `action`               | Action vector; 16-d in this example                                         |
| `task`                 | Natural-language task description of each sample                            |
| Statistics             | Mean/std of `observation.state` and `action`                                |

In this example the 16 dimensions are laid out as:

```text
left_joint_1..7, left_gripper,
right_joint_1..7, right_gripper
```

Camera mapping:

| Raw field                                       | LeRobot field                        |
| ----------------------------------------------- | ------------------------------------ |
| `camera_observations.color_images.camera_head`  | `observation.images.cam_head`        |
| `camera_observations.color_images.camera_left`  | `observation.images.cam_left_wrist`  |
| `camera_observations.color_images.camera_right` | `observation.images.cam_right_wrist` |

The raw state comes from the `puppet.*` columns and the raw action from the `master.*` columns:

```text
puppet.arm_left_position_align.data
puppet.end_effector_left_position_align.data
puppet.arm_right_position_align.data
puppet.end_effector_right_position_align.data

master.arm_left_position_align.data
master.end_effector_left_position_align.data
master.arm_right_position_align.data
master.end_effector_right_position_align.data
```

If your data is already a LeRobot v3 dataset with these features, skip section 4.

## 4. Converting Tianyi / RoboMIND data to LeRobot v3

The conversion script is [`examples/port_datasets/port_tianyi.py`](../port_datasets/port_tianyi.py).

### 4.1 Repo list

Create a text file with one source repo per line, relative to `--src-root`. Empty lines and lines
starting with `#` are ignored:

```text
# tianyi_hang_clothes_repos.txt
hang_clothes/repo_001/success/lerobot_RoboMIND
hang_clothes/repo_002/success/lerobot_RoboMIND
```

The `hang_clothes/` prefix is stripped from every line by default; change it with `--strip-prefix`.

### 4.2 Run the conversion

```bash
python examples/port_datasets/port_tianyi.py \
  --src-root /path/to/tianyi2.5/hang_clothes \
  --repo-list /path/to/tianyi_hang_clothes_repos.txt \
  --output-dir "${DATASET_ROOT}" \
  --repo-id "${DATASET_REPO_ID}" \
  --fps 27 \
  --external-stats /path/to/delta/stats.json
```

The script:

- concatenates the four `puppet.*` columns into a 16-d `observation.state`;
- concatenates the four `master.*` columns into a 16-d `action`;
- renames the three cameras to the names LeRobot / PelicanVLA use;
- retimes sources recorded at 26 or 27 FPS to 27 FPS, rewriting only the video timestamps (no
  re-encoding);
- merges the repos and regenerates the per-episode and dataset statistics;
- optionally replaces the state/action statistics with externally computed (e.g. delta-action) ones.

Notes:

- `--output-dir` must not exist; the script never overwrites a dataset.
- Each source repo must have a single episode-metadata parquet file.
- With `--policy.use_relative_actions=true` the `action` statistics must describe relative (delta)
  actions, so pass the matching `--external-stats`.
- Intermediates go to `<output-dir>_work` and are removed on success.

### 4.3 Inspect the result

```bash
python - <<'PY'
import os
from pathlib import Path
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

root = Path(os.environ["DATASET_ROOT"])
repo_id = os.environ["DATASET_REPO_ID"]

meta = LeRobotDatasetMetadata(repo_id, root=root)
print("fps:", meta.fps)
print("episodes:", meta.total_episodes)
print("frames:", meta.total_frames)
for name, feature in meta.features.items():
    print(" ", name, feature)

sample = LeRobotDataset(repo_id, root=root)[0]
for name in ("observation.state", "action"):
    print(" ", name, sample[name].shape)
PY
```

Expect 27 FPS, three cameras, and a 16-d state and action.

## 5. The PelicanVLA-0.7 base checkpoint

A LeRobot base checkpoint directory contains at least:

```text
config.json
model.safetensors
policy_preprocessor.json
policy_postprocessor.json
```

To build it from a checkpoint of the original code base:

```bash
python examples/pelicanvla_07/convert_original_checkpoint.py \
  --src /path/to/original/360000/pretrained_model \
  --dst "${PELICAN_BASE}" \
  --vlm Qwen/Qwen3.5-2B
```

The conversion keeps the Qwen3.5 VLM, the action expert, the bottleneck tokens and the action
projections. It drops the memory resampler, the future-frame predictor and the EMA vision tower,
which this port does not implement.

The Qwen3.5 location (`--vlm`, a hub id or a local snapshot) is stored in `config.json` and in
`policy_preprocessor.json`. If you move a local Qwen3.5 snapshot, update both:

```bash
PELICAN_QWEN=/path/to/Qwen3.5-2B python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["PELICAN_BASE"])
qwen = os.environ["PELICAN_QWEN"]

config_path = base / "config.json"
config = json.loads(config_path.read_text())
config["vlm_model_name_or_path"] = qwen
config_path.write_text(json.dumps(config, indent=4) + "\n")

processor_path = base / "policy_preprocessor.json"
processor = json.loads(processor_path.read_text())
for step in processor["steps"]:
    if step["registry_name"] == "pelicanvla_07_prompt_processor":
        step["config"]["vlm_model_name_or_path"] = qwen
processor_path.write_text(json.dumps(processor, indent=2) + "\n")
print("updated Qwen path:", qwen)
PY
```

## 6. Smoke training

Run 20 steps first to check data loading, video decoding, the forward and backward passes and
checkpoint saving:

```bash
CUDA_VISIBLE_DEVICES=0 lerobot-train \
  --policy.path="${PELICAN_BASE}" \
  --policy.use_relative_actions=true \
  --policy.gradient_checkpointing=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-5 \
  --policy.scheduler_warmup_steps=10 \
  --policy.scheduler_decay_steps=20 \
  --policy.scheduler_decay_lr=5e-6 \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --batch_size=2 \
  --steps=20 \
  --save_freq=20 \
  --log_freq=1 \
  --num_workers=2 \
  --seed=42 \
  --output_dir="${OUTPUT_ROOT}/pelicanvla_07_smoke" \
  --wandb.enable=false
```

It worked if the loss is finite, training reaches step 20, and
`checkpoints/000020/pretrained_model/` holds the model, the processors and `train_config.json`.

The first start can be slow while the dataset and the ~5 GB model are read from a cold cache.

## 7. Single-GPU training

The configuration below is the one we validated: learning rate `5e-5`, 500 warmup steps, cosine
decay over 40k steps, gradient checkpointing and relative actions.

```bash
CUDA_VISIBLE_DEVICES=0 lerobot-train \
  --policy.path="${PELICAN_BASE}" \
  --policy.use_relative_actions=true \
  --policy.gradient_checkpointing=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-5 \
  --policy.scheduler_warmup_steps=500 \
  --policy.scheduler_decay_steps=40000 \
  --policy.scheduler_decay_lr=5e-6 \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --batch_size=12 \
  --steps=40000 \
  --save_freq=20000 \
  --log_freq=25 \
  --num_workers=8 \
  --seed=42 \
  --output_dir="${OUTPUT_ROOT}/pelicanvla_07_40k" \
  --wandb.enable=false
```

On one 80 GB GPU, batch 12 takes about 28 GB and 1.5-1.7 s per step. Speed depends on the optional
CUDA kernels, the video cache and storage.

If memory runs out, lower `--batch_size` (8, 4, 2 or 1). Keep gradient checkpointing on.

## 8. Multi-GPU training

Multi-GPU training uses Accelerate. With 8 GPUs and 12 samples per GPU the global batch is 96:

```bash
python -m accelerate.commands.launch \
  --multi_gpu \
  --num_processes=8 \
  --mixed_precision=no \
  "$(command -v lerobot-train)" \
  --policy.path="${PELICAN_BASE}" \
  --policy.use_relative_actions=true \
  --policy.gradient_checkpointing=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-5 \
  --policy.scheduler_warmup_steps=500 \
  --policy.scheduler_decay_steps=40000 \
  --policy.scheduler_decay_lr=5e-6 \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --batch_size=12 \
  --steps=40000 \
  --save_freq=20000 \
  --log_freq=25 \
  --num_workers=8 \
  --seed=42 \
  --output_dir="${OUTPUT_ROOT}/pelicanvla_07_40k_8gpu" \
  --wandb.enable=false
```

`--batch_size` is per GPU. The scheduler counts steps, so changing the number of GPUs changes how
much data one schedule covers.

## 9. Resuming

```bash
CUDA_VISIBLE_DEVICES=0 lerobot-train \
  --config_path="${OUTPUT_ROOT}/pelicanvla_07_40k/checkpoints/last/pretrained_model/train_config.json" \
  --resume=true
```

For multi-GPU runs put the same two arguments after the Accelerate command. When resuming, the
saved processor statistics and relative-action settings are authoritative; do not pass a different
set of dataset statistics.

## 10. Troubleshooting

**`import lerobot` resolves to another directory.** The `.venv` was copied and its editable install
still records the old path. Re-run
`uv pip install --python "$PWD/.venv/bin/python" -e "$PWD" --no-deps`.

**`torch.cuda.is_available()` is `False`.** Check `nvidia-smi` on the host; in a container also check
the NVIDIA runtime and the GPU mapping. The model is not meant to be trained on CPU.

**Out of memory.** In order: keep `--policy.gradient_checkpointing=true`, lower `--batch_size`,
install matching `flash-linear-attention` and `causal-conv1d`, use more GPUs.

**`missing image features`.** The dataset must contain every camera the checkpoint was saved with,
with exactly the same names. This example needs `observation.images.cam_head`,
`observation.images.cam_left_wrist` and `observation.images.cam_right_wrist`. For a different camera
set, see how [`libero/01_prepare_libero_base.py`](./libero/01_prepare_libero_base.py) rewrites the
base checkpoint.

**The loss looks wrong with relative actions.** With `--policy.use_relative_actions=true` joint
actions become `action - state`, dimensions whose name contains `gripper` stay absolute, and the
dataset's action mean/std must describe these relative actions. Pass the matching
`--external-stats` when converting the data.

**The output directory already exists.** Neither the conversion nor a new training run overwrites
existing results. Pick a new `--output-dir`, or use `--resume=true` to continue a run.

**An older checkpoint has unknown config fields** (for example `empty_cameras`). Rebuild the base
from the original checkpoint with the current `convert_original_checkpoint.py`.

## 11. Recommended order

```text
1. Install the environment and check CUDA
2. Convert the data with port_tianyi.py (skip if it is already LeRobot v3)
3. Build or download the base checkpoint and check its Qwen3.5 path
4. Run the 20-step smoke training
5. Check that the checkpoint was saved
6. Start the 40k run
7. Resume from checkpoints/last if needed
```

Always run the smoke training before a long run: it catches problems with features, camera names,
statistics, video decoding, memory and the checkpoint config early.
