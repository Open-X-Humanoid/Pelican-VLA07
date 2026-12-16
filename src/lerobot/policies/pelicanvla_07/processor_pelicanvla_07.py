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
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    UnnormalizerProcessorStep,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import OBS_PREFIX, OBS_STATE
from lerobot.utils.import_utils import _transformers_available, require_package

from .action_tokens import BOT_TOKEN, ensure_action_tokens, ensure_bot_token
from .configuration_pelicanvla_07 import PELICANVLA_07_SYSTEM_MESSAGE, PelicanVLA07Config

if TYPE_CHECKING or _transformers_available:
    from transformers.models.qwen3_vl import Qwen3VLProcessor
else:
    Qwen3VLProcessor = None

# The pretrain normalized with `(x - mean) / (std + 1e-6)`.
PELICANVLA_07_NORM_EPS = 1e-6


def resize_with_pad(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Aspect-preserving bilinear resize of `[B, C, H, W]` images in [0, 1], zero-padded to size."""
    cur_height, cur_width = images.shape[-2:]
    if (cur_height, cur_width) == (height, width):
        return images
    scale = min(height / cur_height, width / cur_width)
    new_height, new_width = int(round(cur_height * scale)), int(round(cur_width * scale))
    resized = F.interpolate(images, size=(new_height, new_width), mode="bilinear", align_corners=False)
    pad_top = (height - new_height) // 2
    pad_left = (width - new_width) // 2
    padded = F.pad(
        resized,
        (pad_left, width - new_width - pad_left, pad_top, height - new_height - pad_top),
        value=0.0,
    )
    return padded.clamp(0.0, 1.0)


def discretize_state(state: torch.Tensor, max_state_dim: int) -> np.ndarray:
    """Map a normalized state to 256 bins over [-3, 3], after zero-padding to `max_state_dim`."""
    state = F.pad(state, (0, max(0, max_state_dim - state.shape[-1])))
    state_np = state.float().cpu().numpy() / 3
    return np.asarray(np.digitize(state_np, bins=np.linspace(-1, 1, 257)[:-1]) - 1)


@ProcessorStepRegistry.register(name="pelicanvla_07_prompt_processor")
@dataclass
class PelicanVLA07PromptProcessorStep(ProcessorStep):
    """Build the PelicanVLA-0.7 chat prompt and run the Qwen3.5 processor over it.

    Per sample the prompt is

        system: `system_message`
        user:   <image>... "Task: {task}; Control Mode: <{control_mode}>; State: {bins}"
        assistant (generation prompt) followed by `num_bot_tokens` bottleneck tokens

    padded on the right to `max_length`. The state must already be normalized.
    """

    vlm_model_name_or_path: str = "Qwen/Qwen3.5-2B"
    image_keys: list[str] = field(default_factory=list)
    image_resolution: tuple[int, int] = (224, 224)
    max_length: int = 714
    num_bot_tokens: int = 64
    tokenize_state: bool = True
    max_state_dim: int = 32
    control_mode: str = "joint"
    system_message: str = PELICANVLA_07_SYSTEM_MESSAGE
    task_key: str = "task"

    _processor: Any = field(default=None, init=False, repr=False)
    _bot_token_id: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Load the Qwen3.5 processor and register the action and bottleneck tokens."""
        require_package("transformers", extra="pelicanvla_07")
        height, width = self.image_resolution
        self.image_resolution = (height, width)
        self._processor = Qwen3VLProcessor.from_pretrained(self.vlm_model_name_or_path)
        ensure_action_tokens(self._processor.tokenizer)
        if self.num_bot_tokens:
            self._bot_token_id = ensure_bot_token(self._processor.tokenizer)

    def _user_text(self, task: str, state_bins: np.ndarray | None) -> str:
        """Text of the user turn: task, control mode and, if given, the discretized state."""
        text = f"Task: {task}; Control Mode: <{self.control_mode}>"
        if state_bins is not None:
            text += "; State: " + " ".join(map(str, state_bins))
        return text

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """Add `input_ids`, `attention_mask`, `pixel_values` and `image_grid_thw` to the observation."""
        transition = transition.copy()
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        complementary_data = transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        tasks = complementary_data.get(self.task_key)
        if tasks is None:
            raise ValueError(f"PelicanVLA-0.7 needs a '{self.task_key}' entry in complementary data.")
        if isinstance(tasks, str):
            tasks = [tasks]

        missing = [key for key in self.image_keys if key not in observation]
        if missing:
            raise ValueError(f"PelicanVLA-0.7 is missing image features {missing} in the observation.")
        images = [
            resize_with_pad(observation[key].float(), *self.image_resolution).cpu() for key in self.image_keys
        ]

        state_bins = None
        if self.tokenize_state:
            state = observation.get(OBS_STATE)
            if state is None:
                raise ValueError("PelicanVLA-0.7 writes the state into the prompt but none was provided.")
            state_bins = discretize_state(state, self.max_state_dim)

        bot_prefix = BOT_TOKEN * self.num_bot_tokens
        input_ids, attention_masks, pixel_values, grid_thw = [], [], [], []
        for i, task in enumerate(tasks):
            content: list[dict[str, str]] = [{"type": "image"} for _ in images]
            content.append(
                {
                    "type": "text",
                    "text": self._user_text(str(task), None if state_bins is None else state_bins[i]),
                }
            )
            messages = [
                {"role": "system", "content": self.system_message},
                {"role": "user", "content": content},
            ]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=bool(self.num_bot_tokens)
            )
            inputs = self._processor(
                text=[text + bot_prefix],
                images=[image[i] for image in images],
                do_rescale=False,
                return_tensors="pt",
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
            )
            if (
                self.num_bot_tokens
                and int((inputs.input_ids == self._bot_token_id).sum()) != self.num_bot_tokens
            ):
                raise ValueError(
                    f"The prompt of sample {i} was truncated into its bottleneck block; raise `max_prompt_length`."
                )
            input_ids.append(inputs.input_ids[0])
            attention_masks.append(inputs.attention_mask[0])
            pixel_values.append(inputs.pixel_values)
            grid_thw.append(inputs.image_grid_thw)

        observation[f"{OBS_PREFIX}input_ids"] = torch.stack(input_ids)
        observation[f"{OBS_PREFIX}attention_mask"] = torch.stack(attention_masks)
        observation[f"{OBS_PREFIX}pixel_values"] = torch.cat(pixel_values)
        observation[f"{OBS_PREFIX}image_grid_thw"] = torch.cat(grid_thw)
        transition[TransitionKey.OBSERVATION] = observation
        return transition

    def get_config(self) -> dict[str, Any]:
        """JSON-serializable constructor arguments, saved with the processor."""
        return {
            "vlm_model_name_or_path": self.vlm_model_name_or_path,
            "image_keys": list(self.image_keys),
            "image_resolution": list(self.image_resolution),
            "max_length": self.max_length,
            "num_bot_tokens": self.num_bot_tokens,
            "tokenize_state": self.tokenize_state,
            "max_state_dim": self.max_state_dim,
            "control_mode": self.control_mode,
            "system_message": self.system_message,
            "task_key": self.task_key,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """The prompt tokens are not policy features, so the feature spec is unchanged."""
        return features


def make_pelicanvla_07_pre_post_processors(
    config: PelicanVLA07Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Build the PelicanVLA-0.7 pre/post processors.

    Pre: rename -> batch -> relative actions -> normalize -> prompt + Qwen3.5 processor -> device.
    Post: unnormalize -> absolute actions -> cpu.
    """
    if config.input_features is None or config.output_features is None:
        raise ValueError(
            "`input_features` and `output_features` must be resolved before building the processors."
        )

    steps = make_default_policy_processor_steps(config, dataset_stats)
    features = {**config.input_features, **config.output_features}
    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=config.relative_exclude_joints,
        action_names=config.action_feature_names,
    )

    input_steps: list[ProcessorStep] = [
        steps.rename_observations,
        steps.add_batch_dim,
        relative_step,
        NormalizerProcessorStep(
            features=features,
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
            eps=PELICANVLA_07_NORM_EPS,
        ),
        PelicanVLA07PromptProcessorStep(
            vlm_model_name_or_path=config.vlm_model_name_or_path,
            image_keys=list(config.image_features),
            image_resolution=config.image_resolution,
            max_length=config.prompt_length,
            num_bot_tokens=config.bot_len,
            tokenize_state=config.tokenize_state,
            max_state_dim=config.max_state_dim,
            control_mode=config.control_mode,
            system_message=config.system_message,
        ),
        steps.to_device,
    ]
    output_steps: list[ProcessorStep] = [
        UnnormalizerProcessorStep(
            features=config.output_features,
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
            eps=PELICANVLA_07_NORM_EPS,
        ),
        AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        steps.to_cpu,
    ]
    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)
