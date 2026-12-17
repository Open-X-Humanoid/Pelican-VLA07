#!/usr/bin/env python

# Copyright 2026 WFM System Group, Beijing Innovation Center of Humanoid Robotics (X-Humanoid) and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_STATE

PELICANVLA_07_SYSTEM_MESSAGE = "You are a helpful physical assistant."


@PreTrainedConfig.register_subclass("pelicanvla_07")
@dataclass
class PelicanVLA07Config(PreTrainedConfig):
    """PelicanVLA-0.7: a Qwen3.5 VLM with a flow-matching action expert.

    The expert is a narrower Qwen3.5 text stack that runs layer by layer alongside the VLM and
    attends to its keys and values. With `use_bot_tokens`, `num_bot_tokens` learned slots open
    the assistant turn of the prompt and, with `action_attend_bot_only`, they are the only part
    of the prefix the expert reads.
    """

    # Hub id or local directory of the Qwen3.5 VLM. Its tokenizer and image processor are always
    # read from here; its weights only when `load_vlm_weights` is set.
    vlm_model_name_or_path: str = "Qwen/Qwen3.5-2B"
    # A checkpoint of this policy already carries the VLM weights, so loading them again from
    # `vlm_model_name_or_path` would only be overwritten. Set to False in saved checkpoints.
    load_vlm_weights: bool = True

    # Width of the action expert. Head count and head dim are taken from the VLM, since the
    # expert queries attend to the VLM keys.
    action_expert_hidden_size: int = 1024
    action_expert_intermediate_size: int = 3072

    dtype: str = "bfloat16"  # "bfloat16" or "float32"

    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    # State and action vectors are zero-padded to these widths.
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Images are resized with padding to this resolution before the Qwen image processor.
    image_resolution: tuple[int, int] = (224, 224)

    # Prompt. The normalized state is discretized into 256 bins and written into the prompt
    # when `tokenize_state` is set; otherwise it enters the expert through `state_proj`.
    tokenize_state: bool = True
    # Written into the prompt as "Control Mode: <...>". The pretrain used "joint" for
    # joint-space embodiments and "end_effector" for Cartesian ones.
    control_mode: str = "joint"
    system_message: str = PELICANVLA_07_SYSTEM_MESSAGE
    # Token budget of the prompt excluding the bottleneck block, which is added on top.
    max_prompt_length: int = 650

    # Bottleneck tokens
    use_bot_tokens: bool = True
    num_bot_tokens: int = 64
    action_attend_bot_only: bool = True

    # Detach the prefix keys/values the expert reads, so the action loss does not reach the VLM.
    knowledge_insulation: bool = False
    # Use `F.scaled_dot_product_attention` instead of eager attention in the training forward.
    use_sdpa: bool = False

    # Relative actions: `action -= state` on every dimension whose name does not contain one of
    # `relative_exclude_joints`. The Tianyi finetune keeps joints relative and grippers absolute.
    use_relative_actions: bool = False
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    # Populated at runtime from dataset metadata by make_policy.
    action_feature_names: list[str] | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Training
    gradient_checkpointing: bool = False
    freeze_vision_encoder: bool = False
    train_expert_only: bool = False

    # Optimizer
    optimizer_lr: float = 5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler
    scheduler_warmup_steps: int = 500
    scheduler_decay_steps: int = 40_000
    scheduler_decay_lr: float = 5e-6

    # Unused. Kept only so that config.json files written by earlier revisions, which carry
    # `empty_cameras: 0`, still parse under draccus; padding with empty cameras is not supported.
    empty_cameras: int = 0

    def __post_init__(self):
        """Validate the chunking, dtype and bottleneck settings."""
        super().__post_init__()

        if self.empty_cameras != 0:
            raise ValueError(
                f"PelicanVLA-0.7 does not support empty cameras, got empty_cameras={self.empty_cameras}"
            )

        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )
        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")
        if self.use_bot_tokens and self.num_bot_tokens < 1:
            raise ValueError(
                f"use_bot_tokens needs at least one slot, got num_bot_tokens={self.num_bot_tokens}"
            )

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        if self.input_features is None or self.output_features is None:
            raise ValueError(
                "input_features and output_features must be resolved (e.g. from the dataset) "
                "before calling validate_features()"
            )
        if not self.image_features:
            raise ValueError("PelicanVLA-0.7 needs at least one image feature (`observation.images.*`).")

        if OBS_STATE not in self.input_features:
            self.input_features[OBS_STATE] = PolicyFeature(
                type=FeatureType.STATE, shape=(self.max_state_dim,)
            )

        if ACTION not in self.output_features:
            self.output_features[ACTION] = PolicyFeature(
                type=FeatureType.ACTION, shape=(self.max_action_dim,)
            )

    @property
    def bot_len(self) -> int:
        """Number of bottleneck slots in the prompt (0 when disabled)."""
        return self.num_bot_tokens if self.use_bot_tokens else 0

    @property
    def prompt_length(self) -> int:
        """Padded prompt length, bottleneck block included."""
        return self.max_prompt_length + self.bot_len

    def get_optimizer_preset(self) -> AdamWConfig:
        """Return the AdamW preset built from the `optimizer_*` fields."""
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        """Return the cosine decay with warmup preset built from the `scheduler_*` fields."""
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        """Single-frame observations: no temporal offsets."""
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        """Timestep offsets of the `chunk_size` actions supervised per sample."""
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        """Rewards are not used."""
        return None
