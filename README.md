<p align="center">
  <img src="assets/pelican.png" width="96" alt="Pelican-VLA logo">
</p>

<h1 align="center">Pelican-VLA</h1>

<p align="center">
  <strong>Learning to Act from Memory and Foresight through Predictive Bottleneck Tokens</strong>
</p>

<p align="center">
  WFM System Group, Beijing Innovation Center of Humanoid Robotics (X-Humanoid)
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.06655"><img src="https://img.shields.io/badge/arXiv-2607.06655-b31b1b.svg" alt="arXiv: 2607.06655"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+"></a>
  <a href="https://github.com/huggingface/lerobot"><img src="https://img.shields.io/badge/based%20on-LeRobot%20v0.6.2-yellow" alt="Based on LeRobot v0.6.2"></a>
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/backbone-Qwen3.5--2B-purple" alt="Backbone: Qwen3.5-2B"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.06655">Paper</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#model">Model</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#repository-structure">Repository Structure</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Overview

Pelican-VLA 0.7 is a vision-language-action (VLA) policy for robot manipulation. It couples a
Qwen3.5-2B vision-language backbone with a flow-matching action expert. The two networks
communicate exclusively through 64 learned **predictive bottleneck tokens**. During pretraining,
these tokens also condition an auxiliary predictor of future visual-feature changes. This
predictor is removed at deployment.

This repository provides the official implementation of Pelican-VLA 0.7 as a native policy in
[LeRobot](https://github.com/huggingface/lerobot) (`--policy.type=pelicanvla_07`). It supports
checkpoint conversion, fine-tuning with `lerobot-train`, evaluation with `lerobot-eval` and
deployment on robots supported by LeRobot.

**Key features**

- **Predictive bottleneck tokens.** A fixed set of 64 learned tokens forms the action expert's
  only interface to the visual, linguistic and proprioceptive context.
- **Memory and foresight.** During pretraining, time-stamped visual history supplies memory. An
  auxiliary head predicts visual-feature changes at four horizons within the 50-step action
  chunk, which supplies foresight.
- **Large-scale cross-embodiment pretraining.** The pretraining corpus contains 13,896 hours of
  teleoperated, handheld and simulated demonstrations from 11 collections.
- **LeRobot integration.** The policy uses standard LeRobot datasets, processors and training
  and evaluation tools.


## Model

### Architecture

![Pelican-VLA 0.7 pretraining architecture: 64 bottleneck tokens condition both the action expert and the visual-feature predictor](assets/pretraining.png)

At each decision step, the backbone receives up to three current camera views, the language
instruction, the control mode and the normalized robot state. The state is discretized into
256 bins and written into the prompt as text. The assistant turn begins with 64 learned
bottleneck tokens. The action expert attends to the keys and values of these tokens at every
full-attention layer. It does not attend to any other prefix position.

| Component | Specification |
| --- | --- |
| Vision-language backbone | Qwen3.5-2B (hidden width 2,048) |
| Action expert | Qwen3.5 text stack (hidden width 1,024), fused with the backbone at every fourth layer |
| Bottleneck tokens | 64 |
| Action head | Flow matching over a 50-step action chunk |
| Inference | 10 Euler integration steps, with the prefix key-value cache reused across steps |
| Pretraining-only modules | Visual memory resampler, future visual-feature predictor, EMA target vision encoder |

The pretraining objective combines three terms: the flow-matching action loss, a token
cross-entropy loss over FAST action tokens and subtask annotations, and a visual-feature
prediction loss. The prediction loss shapes the bottleneck representation without adding any
module to the deployed policy.

## Evaluation

Pelican-VLA 0.7 is evaluated in two settings. In the zero-shot setting, the pretrained policy is
deployed without task-specific fine-tuning. In the fine-tuning setting, the policy is first
adapted to the target benchmark or task.

### Zero-Shot Evaluation

#### Real-World Zero-Shot Evaluation

The pretrained policy was deployed on TienKung Station without task-specific fine-tuning.
TienKung Station trajectories are part of the pretraining corpus. This evaluation therefore
measures transfer to unseen tasks on a known embodiment. The policy achieves a mean success rate
of **51.1%** across nine tasks (unweighted mean). Select a preview to open the corresponding
full-speed video.

<table>
  <tr>
    <th align="center">Pick up the purple toy<br>90%</th>
    <th align="center">Put the purple toy on the plate<br>70%</th>
    <th align="center">Put the purple toy in the tray<br>60%</th>
  </tr>
  <tr>
    <td align="center"><a href="assets/real-world/toy-pickup.mp4"><img src="assets/real-world/toy-pickup.gif" alt="Picking up the purple toy"></a></td>
    <td align="center"><a href="assets/real-world/toy-plate.mp4"><img src="assets/real-world/toy-plate.gif" alt="Putting the purple toy on the plate"></a></td>
    <td align="center"><a href="assets/real-world/toy-tray.mp4"><img src="assets/real-world/toy-tray.gif" alt="Putting the purple toy in the tray"></a></td>
  </tr>
  <tr>
    <th align="center">Move the purple toy from the pink plate to the yellow plate<br>50%</th>
    <th align="center">Pick up the tennis ball<br>50%</th>
    <th align="center">Move the ball from the yellow plate to the pink plate<br>40%</th>
  </tr>
  <tr>
    <td align="center"><a href="assets/real-world/toy-plates.mp4"><img src="assets/real-world/toy-plates.gif" alt="Moving the purple toy between plates"></a></td>
    <td align="center"><a href="assets/real-world/ball-pickup.mp4"><img src="assets/real-world/ball-pickup.gif" alt="Picking up the tennis ball"></a></td>
    <td align="center"><a href="assets/real-world/ball-transfer.mp4"><img src="assets/real-world/ball-transfer.gif" alt="Moving the ball between plates"></a></td>
  </tr>
  <tr>
    <th align="center">Put the bottle in the basket<br>40%</th>
    <th align="center">Pick up the tennis ball and put it on the pink plate<br>30%<sup>†</sup></th>
    <th align="center">Put the cloth in the pink basket<br>30%</th>
  </tr>
  <tr>
    <td align="center"><a href="assets/real-world/bottle-basket.mp4"><img src="assets/real-world/bottle-basket.gif" alt="Putting the bottle in the basket"></a></td>
    <td align="center"><a href="assets/real-world/ball-plate.mp4"><img src="assets/real-world/ball-plate.gif" alt="Putting the tennis ball on the pink plate"></a></td>
    <td align="center"><a href="assets/real-world/rag-basket.mp4"><img src="assets/real-world/rag-basket.gif" alt="Putting the cloth in the pink basket"></a></td>
  </tr>
</table>

<p align="center"><em>Each header reports the task success rate. Each preview shows a single representative trial and is accelerated.<br><sup>†</sup> The trial shown is a failure: the ball rolls off the plate after release.</em></p>

#### Simulation Zero-Shot Evaluation (RoboTwin 2.0)

The following RoboTwin 2.0 rollouts were produced without task-specific fine-tuning by the
previous release, [Pelican-VLA 0.5](https://arxiv.org/abs/2607.06655).
Select a preview to open the corresponding full-speed video.

<table>
  <tr>
    <th align="center">Pick up a bottle</th>
    <th align="center">Place a toy car on a platform</th>
    <th align="center">Pick up a beverage bottle</th>
    <th align="center">Turn on a switch</th>
  </tr>
  <tr>
    <td align="center"><a href="assets/robotwin-05/picking-up-bottle.mp4"><img src="assets/robotwin-05/picking-up-bottle.gif" alt="Picking up a bottle"></a></td>
    <td align="center"><a href="assets/robotwin-05/placing-a-toy-car-onto-a-platform.mp4"><img src="assets/robotwin-05/placing-a-toy-car-onto-a-platform.gif" alt="Placing a toy car on a platform"></a></td>
    <td align="center"><a href="assets/robotwin-05/picking-up-a-beverage-bottle.mp4"><img src="assets/robotwin-05/picking-up-a-beverage-bottle.gif" alt="Picking up a beverage bottle"></a></td>
    <td align="center"><a href="assets/robotwin-05/turning-on-a-switch.mp4"><img src="assets/robotwin-05/turning-on-a-switch.gif" alt="Turning on a switch"></a></td>
  </tr>
</table>

### Fine-Tuning Evaluation

#### Simulation Fine-Tuning Evaluation (RoboDojo)

RoboDojo is a
unified simulation and real-world benchmark for generalist robot manipulation policies. Its
simulation suite contains 42 tasks grouped into five dimensions: Generalization, Precision,
Long-Horizon, Memory and Open-ended tasks.

| Model | Average | Avg. (w/o Open) | Generalization | Precision | Long-Horizon | Memory | Open |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pelican-VLA 0.7 (ours)** | **29.91 / 24.80%** | **36.90 / 30.56%** | **31.31 / 25.50%** | **30.70 / 23.50%** | 34.21 / 22.25% | **51.37 / 51.00%** | 1.96 / 1.75% |
| DM0.5 | 24.90 / 19.34% | 30.51 / 23.66% | 15.78 / 10.95% | 24.82 / 16.75% | 33.70 / 19.50% | 47.74 / 47.44% | 2.43 / 2.08% |
| Meituan-Robotics-0 | 21.68 / 15.73% | 26.03 / 18.70% | 16.31 / 10.50% | 21.24 / 11.17% | 27.07 / 13.92% | 39.52 / 39.22% | **4.28 / 3.83%** |
| GalaxeaVLA (G0.5) | 20.23 / 14.88% | 24.86 / 18.21% | 18.46 / 12.83% | 28.25 / 20.42% | **44.12 / 32.25%** | 8.61 / 7.33% | 1.73 / 1.58% |
| Xiaomi-Robotics-1 | 20.07 / 13.93% | 24.11 / 16.52% | 23.55 / 17.00% | 26.69 / 18.83% | 38.39 / 23.67% | 7.81 / 6.56% | 3.94 / 3.58% |
| Hy-Embodied-0.5-VLA | 13.07 / 8.80% | 16.17 / 10.86% | 11.78 / 8.39% | 13.81 / 8.00% | 25.74 / 14.92% | 13.37 / 12.11% | 0.65 / 0.58% |
| π0.5 | 11.44 / 6.93% | 13.80 / 8.25% | 13.38 / 8.17% | 12.40 / 5.50% | 23.54 / 14.67% | 5.89 / 4.67% | 1.98 / 1.67% |

Each cell reports score / success rate. The best result in each column is shown in bold.

#### Real-World Fine-Tuning Evaluation

Pelican-VLA 0.7 was fine-tuned on task-specific demonstrations with the Tianyi humanoid robot
to take a T-shirt out of a basin and hang it on a drying rack. The task consists of two
stages: the robot first locates the collar of the T-shirt and then hangs the T-shirt on the
rack. Select a preview to open the corresponding full-speed video.

<table>
  <tr>
    <th align="center">Stage 1: Locate the T-shirt collar<br>30%</th>
    <th align="center">Stage 2: Hang the T-shirt on the drying rack<br>70%</th>
  </tr>
  <tr>
    <td align="center"><a href="assets/real-world-finetune/find-collar.mp4"><img src="assets/real-world-finetune/find-collar.gif" alt="Locating the collar of the T-shirt in the basin"></a></td>
    <td align="center"><a href="assets/real-world-finetune/hang-clothes.mp4"><img src="assets/real-world-finetune/hang-clothes.gif" alt="Hanging the T-shirt on the drying rack"></a></td>
  </tr>
</table>

<p align="center"><em>Each header reports the success rate of the corresponding stage. Each preview shows a single representative trial and is accelerated.</em></p>

## Getting Started

### Requirements

- Linux with Python 3.12 or later
- [uv](https://github.com/astral-sh/uv) for environment management
- An NVIDIA GPU with CUDA for fine-tuning. With gradient checkpointing, a batch size of 12
  requires approximately 28 GB of GPU memory.
- FFmpeg (including `ffprobe`) for video datasets

### Installation

The `lerobot` package on PyPI does not include Pelican-VLA 0.7. Install this repository from
source:

```bash
git clone <repository-url> pelicanvla07
cd pelicanvla07
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[pelicanvla_07,training,test]"
```

For best performance on CUDA, install builds of
[`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) and
[`causal-conv1d`](https://github.com/Dao-AILab/causal-conv1d) that match your PyTorch and CUDA
versions. Without these packages, Qwen3.5 falls back to a slower PyTorch implementation of its
linear-attention layers.

### Verifying the Installation

```bash
python -m pytest -q tests/policies/pelicanvla_07/
```

The tests use a small, randomly initialized model and do not require Pelican-VLA weights. They
load the tokenizer and image processor from `Qwen/Qwen3.5-2B`. For offline testing, set
`LEROBOT_TEST_QWEN35_PATH` to a local Qwen3.5-2B snapshot.

### Preparing a Checkpoint

A Pelican-VLA 0.7 checkpoint in LeRobot format is a directory containing `config.json`,
`model.safetensors`, `policy_preprocessor.json` and `policy_postprocessor.json`. Set
`PELICAN_BASE` to this directory.

To convert a checkpoint produced by the original training codebase, pass its
`pretrained_model` directory to the converter:

```bash
export PELICAN_BASE="$PWD/outputs/pelicanvla_07_base"
python examples/pelicanvla_07/convert_original_checkpoint.py \
  --src /path/to/original/pretrained_model \
  --dst "$PELICAN_BASE" \
  --vlm Qwen/Qwen3.5-2B
```

The converter records the Qwen3.5 model identifier or local path in the policy and processor
configurations. This location must remain accessible at runtime for tokenization and image
preprocessing.

### Fine-Tuning

The example below runs a 20-step smoke test on a local LeRobot v3 dataset with joint-position
actions. The dataset is expected to provide the following features:

| Feature | Expected format |
| --- | --- |
| RGB observations | `observation.images.cam_head`, `observation.images.cam_left_wrist`, `observation.images.cam_right_wrist` |
| Robot state and action | `observation.state` and `action`, with identical joint ordering |
| Instruction | A natural-language `task` string |
| Normalization statistics | Mean and standard deviation of state and action, computed in the action representation selected below |

When `use_relative_actions=true`, the preprocessor subtracts the current state from the
joint-position targets before normalization. Dimensions whose names contain `gripper` remain
absolute. Action statistics must be computed under the same convention. If the dataset already
stores relative actions, set this option to `false`.

```bash
export DATASET_ROOT=/path/to/lerobot_v3_dataset
export DATASET_REPO_ID=local/my_dataset

lerobot-train \
  --policy.path="$PELICAN_BASE" \
  --policy.device=cuda \
  --policy.use_relative_actions=true \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-5 \
  --policy.scheduler_warmup_steps=10 \
  --policy.scheduler_decay_steps=20 \
  --policy.scheduler_decay_lr=5e-6 \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --batch_size=2 --steps=20 --save_freq=20 \
  --log_freq=1 --num_workers=2 --seed=42 \
  --output_dir=outputs/pelicanvla_07_smoke \
  --wandb.enable=false
```

A successful run reports finite losses and writes the model and processors to
`outputs/pelicanvla_07_smoke/checkpoints/000020/pretrained_model/`.

For full-scale training, use 40,000 steps with a batch size of 12, 500 warm-up steps and
`scheduler_decay_steps=40000`. On a single 80 GB GPU, each step takes approximately 1.5 to
1.7 seconds. The [fine-tuning guide](./examples/pelicanvla_07/README.md) describes data
preparation, multi-GPU training and resumption.

### Documentation

| Topic | Location |
| --- | --- |
| Data preparation, full fine-tuning, multi-GPU training and resumption | [`examples/pelicanvla_07/README.md`](./examples/pelicanvla_07/README.md) |
| 数据准备、单卡与多卡微调、断点续训（中文） | [`examples/pelicanvla_07/README_zh.md`](./examples/pelicanvla_07/README_zh.md) |
| Policy configuration, processors and action representation | [`docs/source/pelicanvla_07.mdx`](./docs/source/pelicanvla_07.mdx) |
| Two-camera adaptation, fine-tuning and evaluation on LIBERO | [`examples/pelicanvla_07/libero/README.md`](./examples/pelicanvla_07/libero/README.md) |
| Conversion of Tianyi 2.5 and RoboMIND dual-arm data to LeRobot v3 | [`examples/port_datasets/port_tianyi.py`](./examples/port_datasets/port_tianyi.py) |

## Repository Structure

This repository is a fork of LeRobot v0.6.2. The Pelican-VLA 0.7 additions are listed below.
All other components behave as in upstream LeRobot.

| Path | Description |
| --- | --- |
| [`src/lerobot/policies/pelicanvla_07/`](./src/lerobot/policies/pelicanvla_07) | Policy, configuration and processors |
| [`examples/pelicanvla_07/`](./examples/pelicanvla_07) | Fine-tuning guides and checkpoint converter |
| [`examples/pelicanvla_07/libero/`](./examples/pelicanvla_07/libero) | LIBERO fine-tuning and evaluation scripts |
| [`examples/port_datasets/port_tianyi.py`](./examples/port_datasets/port_tianyi.py) | Tianyi 2.5 / RoboMIND dataset converter |
| [`docs/source/pelicanvla_07.mdx`](./docs/source/pelicanvla_07.mdx) | Model documentation |
| [`tests/policies/pelicanvla_07/`](./tests/policies/pelicanvla_07) | Unit tests |
| [`assets/`](./assets) | Figures, demonstration videos and evaluation results |

A complete list of added and modified files is provided in [`NOTICE`](./NOTICE). For topics
not specific to Pelican-VLA 0.7, such as datasets, hardware setup, other policies and the
command-line interface, refer to the
[LeRobot documentation](https://huggingface.co/docs/lerobot/index).

## Citation

If you find Pelican-VLA 0.7 useful in your research, please cite:

```bibtex
@misc{pelicanvla07,
  title  = {Pelican-VLA 0.7: Learning to Act from Memory and Foresight through Predictive Bottleneck Tokens},
  author = {{WFM System Group, Beijing Innovation Center of Humanoid Robotics (X-Humanoid)}},
  year   = {2026}
}
```

Please also cite Pelican-VLA 0.5, on which this work builds:

```bibtex
@article{ding2026pelican,
  title   = {Pelican-VLA 0.5: Attending Before Acting Benefits Generalization},
  author  = {Ding, Zeyuan and Liu, Wenhai and Xu, Yang and Hu, Jiayu and
             Chen, Yinda and Zhang, Yi and Dai, Yong and Tang, Jian and Ju, Xiaozhu},
  journal = {arXiv preprint arXiv:2607.06655},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.06655}
}
```

## License

The source code is released under the [Apache License 2.0](./LICENSE), consistent with
LeRobot. Third-party attributions are listed in [`NOTICE`](./NOTICE). Pelican-VLA model
weights are subject to the license stated on their model card and to the license of the
Qwen3.5 backbone.

## Acknowledgements

Pelican-VLA 0.7 builds on [LeRobot](https://github.com/huggingface/lerobot) by Hugging Face
and on the [Qwen3.5](https://huggingface.co/Qwen) models by the Qwen team. We thank the authors
of these projects for making their work openly available.
