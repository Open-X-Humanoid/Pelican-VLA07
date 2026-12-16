# PelicanVLA-0.7 on LIBERO: fine-tune and evaluate

Scripts that fine-tune the 360k PelicanVLA-0.7 pretrain on LIBERO and evaluate it in the LIBERO
simulator. All paths and hyperparameters live in `env.sh` and can be overridden from the shell.

| Step | Script                      | What it does                                                                                                                                  |
| ---- | --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| 0    | `00_setup_libero_env.sh`    | Installs `hf-libero` and its assets into `.venv`, writes `${LIBERO_HOME}/config.yaml`, renders one env as a self-check. Run once per machine. |
| 1    | `01_prepare_libero_base.py` | Converts the original checkpoint and rewrites it for LIBERO (2 cameras, 8-d state, 7-d action). Called by steps 2 and 3, idempotent.          |
| 2    | `02_train_local_smoke.sh`   | Single-GPU smoke run (50 steps, saves at 25 and 50).                                                                                          |
| 3    | `03_train_8gpu.sh`          | The real run: 40k steps, checkpoint every 20k, 8 GPUs.                                                                                        |
| 4    | `04_eval_libero.sh`         | `lerobot-eval` on LIBERO for a checkpoint.                                                                                                    |

## Inputs

| Variable                | Required | Meaning                                                                                  |
| ----------------------- | -------- | ---------------------------------------------------------------------------------------- |
| `LIBERO_DATASET_ROOT`   | yes      | Local LeRobot v3 LIBERO dataset with the keys `image`, `wrist_image`, `state`, `actions` |
| `PELICAN_ORIGINAL_CKPT` | yes      | Original-format PelicanVLA-0.7 `pretrained_model` directory                              |
| `QWEN_PATH`             | no       | Qwen3.5-2B hub id or local snapshot, default `Qwen/Qwen3.5-2B`                           |
| `OUTPUT_ROOT`           | no       | Where the LIBERO base, runs and evaluations go, default `outputs/pelicanvla_07_libero`   |
| `LIBERO_HOME`           | no       | LIBERO `config.yaml` and assets, default `outputs/libero_home`                           |

The Qwen3.5 path is written into the base checkpoint's config and processor, so if it changes,
rebuild the base with `python 01_prepare_libero_base.py --force ...`. On a machine without Hub
access, set `HF_HUB_OFFLINE=1` and point `QWEN_PATH` at a local snapshot.

## Commands

```bash
export LIBERO_DATASET_ROOT=/path/to/libero
export PELICAN_ORIGINAL_CKPT=/path/to/pelicanvla_07/360000/pretrained_model

bash examples/pelicanvla_07/libero/00_setup_libero_env.sh            # once

# local smoke test (1 GPU)
bash examples/pelicanvla_07/libero/02_train_local_smoke.sh
TASK_IDS='[0]' bash examples/pelicanvla_07/libero/04_eval_libero.sh \
  outputs/pelicanvla_07_libero/pelicanvla_07_libero_smoke/checkpoints/000050/pretrained_model libero_spatial 2

# 40k steps, 8 GPUs, saves checkpoints/020000 and checkpoints/040000
bash examples/pelicanvla_07/libero/03_train_8gpu.sh
RESUME=1 bash examples/pelicanvla_07/libero/03_train_8gpu.sh          # resume from checkpoints/last

# full LIBERO benchmark: 4 suites x 10 tasks x 10 episodes
bash examples/pelicanvla_07/libero/04_eval_libero.sh \
  outputs/pelicanvla_07_libero/pelicanvla_07_libero_ft40000/checkpoints/040000/pretrained_model
```

The training command that `03_train_8gpu.sh` expands to:

```bash
python -m accelerate.commands.launch --multi_gpu --num_processes=8 --mixed_precision=no \
  $(which lerobot-train) \
  --policy.path=outputs/pelicanvla_07_libero/pelicanvla_07_libero_base \
  --policy.gradient_checkpointing=true --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-5 --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=40000 --policy.scheduler_decay_lr=5e-6 \
  --dataset.repo_id=local/libero --dataset.root=${LIBERO_DATASET_ROOT} \
  --rename_map='{"image":"observation.images.image","wrist_image":"observation.images.image2","state":"observation.state","actions":"action"}' \
  --batch_size=32 --steps=40000 --save_freq=20000 --log_freq=50 --num_workers=8 --seed=42 \
  --output_dir=outputs/pelicanvla_07_libero/pelicanvla_07_libero_ft40000 --wandb.enable=false
```

For several nodes see the header of `03_train_8gpu.sh`; `LIBERO_BASE` must then be on a shared
filesystem.

## Design choices

- **Why a LIBERO base checkpoint.** The converted pretrain saves its three pretrain cameras
  (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) in the prompt step of `policy_preprocessor.json`.
  `lerobot-train --policy.path` only overrides the normalizer, rename and device steps of a saved
  processor, so a two-camera dataset would fail with "missing image features". Step 1 rewrites
  `input_features` to `observation.images.image/image2` (3x256x256) and `observation.state` (8),
  sets `control_mode=end_effector`, and regenerates the processors.
- **No relative actions.** LIBERO actions are already end-effector deltas, so
  `use_relative_actions=false`. State and action are normalized with the dataset's mean/std.
- **`--rename_map`.** The dataset stores `image`, `wrist_image`, `state`, `actions`; the LIBERO env
  emits `observation.images.image/image2` and `observation.state`, so evaluation needs no map.
- **Evaluation.** Env images are rendered at 256x256 like the dataset. `N_ACTION_STEPS` (default 10)
  of each 50-step chunk are executed before replanning; override it from the shell.

## Resources

On one 80 GB GPU (A800) with gradient checkpointing and without the `causal-conv1d` /
`flash-linear-attention` fast path:

| Batch size per GPU | Memory  | Time per step |
| ------------------ | ------- | ------------- |
| 16                 | 27.7 GB | 2.3 s         |
| 32                 | 37.7 GB | 3.7 s         |

40k steps at batch 32 per GPU therefore take roughly 40 hours or more; lower `BATCH_SIZE` or
`STEPS` if that is too long. Each checkpoint with optimizer state is about 15 GB. One LIBERO
evaluation episode takes 35-50 s.

## Troubleshooting

- **The first step is slow.** The first step can take a few minutes while the dataset and the
  weights are read into the page cache; later steps are steady.
- **`import lerobot` resolves to another checkout.** A virtualenv copied from another directory keeps
  its editable install pointing there. `env.sh` refuses to run in that case and prints the
  `uv pip install -e . --no-deps` command that fixes it.
- **An asset download stalls.** Re-run `00_setup_libero_env.sh`; `snapshot_download` resumes.
- **The arena XMLs do not find their assets.** Some of them ignore `config.yaml` and resolve assets
  relative to the package, so `00_setup_libero_env.sh` symlinks `libero/libero/assets` to
  `${LIBERO_HOME}/assets`. Re-run it after reinstalling `hf-libero`.
