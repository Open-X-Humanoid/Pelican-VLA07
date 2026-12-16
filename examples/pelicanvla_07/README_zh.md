# PelicanVLA-0.7 数据处理与微调

[English](./README.md)

本文介绍如何在 LeRobot 中用自己的机器人数据微调 PelicanVLA-0.7，包括：

1. 将 Tianyi 2.5 / RoboMIND 格式的双臂数据转换成标准 LeRobot v3 数据集；
2. 准备 LeRobot 格式的 PelicanVLA-0.7 基座 checkpoint；
3. 冒烟测试、单卡训练、多卡训练和断点续训。

本文以双臂挂衣服任务为例：3 个相机（头部、左腕、右腕），27 FPS，16 维 state 和 action。模型本身的说明见 [`docs/source/pelicanvla_07.mdx`](../../docs/source/pelicanvla_07.mdx)；在 LIBERO 上微调和评测见 [`libero/`](./libero)。

## 1. 整体流程

```text
原始 Tianyi/RoboMIND 数据
  -> 合并双臂 state/action、重命名相机、统一 FPS、计算统计量
  -> 标准 LeRobot v3 数据集
  -> 加载 PelicanVLA-0.7 360k 基座
  -> lerobot-train 微调
  -> checkpoints/<step>/pretrained_model
```

下面的命令使用这些变量，请改成自己的路径：

```bash
export DATASET_ROOT=/path/to/lerobot_data/tianyi_hang_clothes   # LeRobot v3 数据集
export DATASET_REPO_ID=local/tianyi_hang_clothes
export PELICAN_BASE=/path/to/pelicanvla_07_base                 # LeRobot 基座 checkpoint
export OUTPUT_ROOT=./outputs
```

## 2. 环境准备

```bash
git clone <本仓库地址> lerobot-pelicanvla
cd lerobot-pelicanvla
uv venv --python 3.12 .venv
uv pip install -e ".[pelicanvla_07]"
source .venv/bin/activate
unset PYTHONPATH
```

确认 Python 加载的是当前仓库，并检查 CUDA 和 ffmpeg：

```bash
python -c 'import lerobot; print(lerobot.__file__)'   # 应为 <仓库>/src/lerobot/__init__.py
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'
ffmpeg -version && ffprobe -version
```

训练必须能看到 CUDA。数据转换需要 `ffmpeg` 和 `ffprobe`。

如果 `.venv` 是从其他目录复制来的，editable install 仍指向旧目录，用下面的命令重新绑定到当前仓库：

```bash
uv pip install --python "$PWD/.venv/bin/python" -e "$PWD" --no-deps
```

### 可选的 CUDA 加速依赖

Qwen3.5 的线性注意力层在安装了 `flash-linear-attention` 和 `causal-conv1d` 时会使用它们。没有它们也能运行，但会走更慢、更占显存的 PyTorch fallback。请安装与当前 PyTorch/CUDA 匹配的版本。它们不在 `uv.lock` 中，之后执行 `uv sync` 可能会把它们删掉。

## 3. 数据格式要求

| 字段                   | 要求                                                   |
| ---------------------- | ------------------------------------------------------ |
| `observation.images.*` | 一个或多个 RGB 相机；本例使用头部、左腕、右腕 3 个相机 |
| `observation.state`    | 机器人状态向量；本例为 16 维                           |
| `action`               | 动作向量；本例为 16 维                                 |
| `task`                 | 每个样本对应的自然语言任务描述                         |
| 统计量                 | `observation.state` 和 `action` 的 mean/std            |

本例 16 维的顺序为：

```text
left_joint_1..7, left_gripper,
right_joint_1..7, right_gripper
```

相机字段映射：

| 原始字段                                        | LeRobot 字段                         |
| ----------------------------------------------- | ------------------------------------ |
| `camera_observations.color_images.camera_head`  | `observation.images.cam_head`        |
| `camera_observations.color_images.camera_left`  | `observation.images.cam_left_wrist`  |
| `camera_observations.color_images.camera_right` | `observation.images.cam_right_wrist` |

原始 state 来自 `puppet.*` 字段，原始 action 来自 `master.*` 字段：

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

如果你的数据已经是带有上述字段的 LeRobot v3 数据集，可以跳过第 4 节。

## 4. 将 Tianyi / RoboMIND 数据转换成 LeRobot v3

转换脚本为 [`examples/port_datasets/port_tianyi.py`](../port_datasets/port_tianyi.py)。

### 4.1 准备 repo 列表

创建一个文本文件，每行写一个相对 `--src-root` 的源 repo 路径，空行和以 `#` 开头的行会被忽略：

```text
# tianyi_hang_clothes_repos.txt
hang_clothes/repo_001/success/lerobot_RoboMIND
hang_clothes/repo_002/success/lerobot_RoboMIND
```

默认会从每一行移除 `hang_clothes/` 前缀，可通过 `--strip-prefix` 调整。

### 4.2 执行转换

```bash
python examples/port_datasets/port_tianyi.py \
  --src-root /path/to/tianyi2.5/hang_clothes \
  --repo-list /path/to/tianyi_hang_clothes_repos.txt \
  --output-dir "${DATASET_ROOT}" \
  --repo-id "${DATASET_REPO_ID}" \
  --fps 27 \
  --external-stats /path/to/delta/stats.json
```

脚本会依次：

- 将 4 个 `puppet.*` 字段拼成 16 维 `observation.state`；
- 将 4 个 `master.*` 字段拼成 16 维 `action`；
- 将三个相机改成 LeRobot/PelicanVLA 使用的名字；
- 将 26/27 FPS 的数据统一到 27 FPS，视频只重写时间戳，不重新编码；
- 合并多个 repo，重新生成 episode 和全数据集统计量；
- 可选：用外部计算的（例如 delta action）统计量替换 state/action 统计量。

注意事项：

- `--output-dir` 必须不存在，脚本不会覆盖已有数据集。
- 每个源 repo 只能有一个 episode metadata parquet 文件。
- 训练使用 `--policy.use_relative_actions=true` 时，`action` 的统计量必须是 relative/delta action 的统计量，因此要传入对应的 `--external-stats`。
- 中间目录为 `<output-dir>_work`，成功后自动清理。

### 4.3 检查转换结果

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

预期结果：27 FPS、3 个相机、16 维 state 和 16 维 action。

## 5. PelicanVLA-0.7 基座 checkpoint

LeRobot 基座目录至少包含：

```text
config.json
model.safetensors
policy_preprocessor.json
policy_postprocessor.json
```

从原始代码库的 checkpoint 生成基座：

```bash
python examples/pelicanvla_07/convert_original_checkpoint.py \
  --src /path/to/original/360000/pretrained_model \
  --dst "${PELICAN_BASE}" \
  --vlm Qwen/Qwen3.5-2B
```

转换会保留 Qwen3.5 VLM、action expert、bottleneck token 和 action projection，丢弃当前移植未实现的 memory resampler、future-frame predictor 和 EMA vision tower。

Qwen3.5 的位置（`--vlm`，hub id 或本地目录）会写入 `config.json` 和 `policy_preprocessor.json`。如果移动了本地 Qwen3.5 目录，需要同时更新两处：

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

## 6. 冒烟训练

先只跑 20 步，验证数据加载、视频解码、前向/反向传播和 checkpoint 保存：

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

成功标志：loss 为有限数值，训练到第 20 步，`checkpoints/000020/pretrained_model/` 中包含模型、processor 和 `train_config.json`。

首次启动可能较慢：需要从冷缓存读取数据集和约 5 GB 的模型。

## 7. 单卡训练

下面是我们验证过的配置：学习率 `5e-5`、500 步 warmup、40k 步 cosine decay、gradient checkpointing、relative actions。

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

单张 80 GB GPU、batch size 12 时约占 28 GB 显存，约 1.5～1.7 秒/步。实际速度取决于是否安装 CUDA 加速依赖、视频缓存和存储速度。

显存不足时降低 `--batch_size`（8、4、2 或 1），不要关闭 gradient checkpointing。

## 8. 多卡训练

多卡使用 Accelerate。8 张 GPU、每卡 batch size 12 时，全局 batch size 为 96：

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

`--batch_size` 是每张 GPU 的 batch size。scheduler 按 step 计数，所以 GPU 数量变化后，一个完整 schedule 覆盖的数据量也会变化。

## 9. 断点续训

```bash
CUDA_VISIBLE_DEVICES=0 lerobot-train \
  --config_path="${OUTPUT_ROOT}/pelicanvla_07_40k/checkpoints/last/pretrained_model/train_config.json" \
  --resume=true
```

多卡续训时，把相同的两个参数放到 Accelerate 命令后。续训时以保存下来的 processor 统计量和 relative-action 配置为准，不要重新指定一套不一致的统计量。

## 10. 常见问题

**`import lerobot` 指向其他目录。** `.venv` 是复制来的，editable install 仍记录旧路径。重新执行 `uv pip install --python "$PWD/.venv/bin/python" -e "$PWD" --no-deps`。

**`torch.cuda.is_available()` 为 `False`。** 先确认宿主机 `nvidia-smi` 正常；在容器中还要确认 NVIDIA runtime 和 GPU 映射。该模型不适合用 CPU 训练。

**显存不足。** 依次尝试：保持 `--policy.gradient_checkpointing=true`、降低 `--batch_size`、安装匹配的 `flash-linear-attention` 和 `causal-conv1d`、使用多卡训练。

**`missing image features`。** 数据集必须包含 checkpoint 保存时的全部相机，名字完全一致。本例需要 `observation.images.cam_head`、`observation.images.cam_left_wrist` 和 `observation.images.cam_right_wrist`。相机配置不同时，可参考 [`libero/01_prepare_libero_base.py`](./libero/01_prepare_libero_base.py) 改写基座 checkpoint 的做法。

**relative action 的 loss 异常。** 使用 `--policy.use_relative_actions=true` 时，关节动作会转换为 `action - state`，名字包含 `gripper` 的维度保持绝对动作，数据集中的 action mean/std 必须描述这种 relative action。转换数据时请传入对应的 `--external-stats`。

**输出目录已经存在。** 数据转换和新的训练任务都不会覆盖已有结果。请换一个新的 `--output-dir`；要继续旧任务，使用 `--resume=true`。

**旧 checkpoint 报未知配置字段**（例如 `empty_cameras`）。用当前版本的 `convert_original_checkpoint.py` 从原始 checkpoint 重新生成基座。

## 11. 推荐的执行顺序

```text
1. 安装环境并确认 CUDA
2. 用 port_tianyi.py 转换数据（已是 LeRobot v3 则跳过）
3. 生成或下载基座 checkpoint，并确认其中的 Qwen3.5 路径
4. 运行 20 步冒烟训练
5. 确认 checkpoint 能正常保存
6. 启动 40k 正式训练
7. 需要时从 checkpoints/last 断点续训
```

开始长时间训练之前，务必先完成冒烟训练，尽早发现数据字段、相机名字、统计量、视频解码、显存和 checkpoint 配置方面的问题。
