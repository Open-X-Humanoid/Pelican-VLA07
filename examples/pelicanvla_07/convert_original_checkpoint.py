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

"""Convert a checkpoint of the original PelicanVLA-0.7 training code into a LeRobot policy.

The original checkpoints carry modules this port does not implement (the visual memory
resampler, the future-frame predictor and its EMA vision tower); their weights are dropped.
Everything else -- the Qwen3.5 VLM, the action expert, the bottleneck embeddings and the action
projections -- keeps its parameter name, so it loads one to one.

    python examples/pelicanvla_07/convert_original_checkpoint.py \
        --src /path/to/original/pretrained_model \
        --dst ./pelicanvla_07_base \
        --vlm Qwen/Qwen3.5-2B
"""

import argparse
import json
import logging
from pathlib import Path

from safetensors.torch import load_file

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.pelicanvla_07 import (
    PelicanVLA07Config,
    PelicanVLA07Policy,
    make_pelicanvla_07_pre_post_processors,
)
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

DROPPED_PREFIXES = ("model.memory_resampler.", "model.future_predictor.", "model.ema_visual.")
COPIED_FIELDS = (
    "action_expert_hidden_size",
    "action_expert_intermediate_size",
    "dtype",
    "chunk_size",
    "n_action_steps",
    "max_state_dim",
    "max_action_dim",
    "num_inference_steps",
    "time_sampling_beta_alpha",
    "time_sampling_beta_beta",
    "time_sampling_scale",
    "time_sampling_offset",
    "min_period",
    "max_period",
    "tokenize_state",
    "use_bot_tokens",
    "num_bot_tokens",
    "action_attend_bot_only",
    "knowledge_insulation",
    "use_sdpa",
)
# The camera slots the pretrain filled: a global view and the two wrist views.
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def build_config(src_config: dict, vlm: str) -> PelicanVLA07Config:
    if src_config.get("action_expert_adarms"):
        raise NotImplementedError("Checkpoints trained with action_expert_adarms=True are not supported.")
    for flag in ("use_memory", "use_future_loss", "enable_vqa_loss"):
        if src_config.get(flag):
            logging.warning("Dropping %s: this port trains the flow-matching action loss only.", flag)

    resolution = tuple(src_config.get("image_resolution", (224, 224)))
    input_features = {
        f"{OBS_IMAGES}.{camera}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, *resolution))
        for camera in CAMERAS
    }
    input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(src_config["max_state_dim"],))
    output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(src_config["max_action_dim"],))}
    return PelicanVLA07Config(
        vlm_model_name_or_path=vlm,
        load_vlm_weights=False,
        image_resolution=resolution,
        input_features=input_features,
        output_features=output_features,
        device="cpu",
        push_to_hub=False,
        **{name: src_config[name] for name in COPIED_FIELDS},
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", type=Path, required=True, help="Original `pretrained_model` directory.")
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument(
        "--vlm",
        default=None,
        help="Qwen3.5 hub id or local directory (default: the one recorded in the source config).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    src_config = json.loads((args.src / "config.json").read_text())
    config = build_config(src_config, args.vlm or src_config["vlm_model_name_or_path"])
    policy = PelicanVLA07Policy(config)

    state_dict = load_file(args.src / "model.safetensors")
    dropped = [key for key in state_dict if key.startswith(DROPPED_PREFIXES)]
    state_dict = {key: value for key, value in state_dict.items() if key not in dropped}
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    # The input embedding is tied to `lm_head`, which is what the original checkpoint stores.
    missing = [key for key in missing if not key.endswith("language_model.embed_tokens.weight")]
    logging.info("Dropped %d tensors of unsupported modules", len(dropped))
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    logging.info("Loaded %d tensors", len(state_dict))

    preprocessor, postprocessor = make_pelicanvla_07_pre_post_processors(config)
    policy.save_pretrained(args.dst)
    preprocessor.save_pretrained(args.dst)
    postprocessor.save_pretrained(args.dst)
    logging.info("Wrote %s", args.dst)


if __name__ == "__main__":
    main()
