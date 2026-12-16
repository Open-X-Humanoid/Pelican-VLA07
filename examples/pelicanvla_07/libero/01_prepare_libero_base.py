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

"""Turn the original PelicanVLA-0.7 pretrained checkpoint into a LeRobot base checkpoint for LIBERO.

`convert_original_checkpoint.py` keeps the pretrain's three camera slots (`cam_head`,
`cam_left_wrist`, `cam_right_wrist`) and writes them into the saved processor. `lerobot-train
--policy.path=...` only overrides the normalizer / rename / device steps of a saved processor, so a
two-camera LIBERO run would stop at "missing image features". This script converts the weights and
then rewrites the feature layout for LIBERO:

  * cameras   observation.images.image / observation.images.image2   (3, 256, 256)
  * state     observation.state                                      (8,)
  * action    action                                                 (7,)
  * control_mode = "end_effector"; use_relative_actions = False (LIBERO actions are already deltas)
  * STATE / ACTION normalized with MEAN_STD, statistics supplied by the dataset at training time

Idempotent: an existing `--dst` with a `model.safetensors` is left alone unless `--force` is given.

    python 01_prepare_libero_base.py \
        --src /path/to/pelicanvla_07/360000/pretrained_model \
        --dst ./outputs/pelicanvla_07_libero/pelicanvla_07_libero_base \
        --vlm Qwen/Qwen3.5-2B
"""

import argparse
import importlib.util
import json
import logging
import shutil
from pathlib import Path

from safetensors.torch import load_file

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.pelicanvla_07 import PelicanVLA07Policy, make_pelicanvla_07_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

CONVERTER = Path(__file__).resolve().parents[1] / "convert_original_checkpoint.py"
LIBERO_CAMERAS = ("image", "image2")
LIBERO_IMAGE_SHAPE = (3, 256, 256)
LIBERO_STATE_DIM = 8
LIBERO_ACTION_DIM = 7


def load_converter():
    spec = importlib.util.spec_from_file_location("pelican_convert", CONVERTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", type=Path, required=True, help="Original `pretrained_model` directory.")
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--vlm", required=True, help="Qwen3.5 hub id or local directory.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if (args.dst / "model.safetensors").exists() and not args.force:
        logging.info("%s already holds a checkpoint, nothing to do (use --force to rebuild).", args.dst)
        return
    if args.dst.exists():
        shutil.rmtree(args.dst)

    converter = load_converter()
    src_config = json.loads((args.src / "config.json").read_text())
    config = converter.build_config(src_config, args.vlm)

    config.input_features = {
        f"{OBS_IMAGES}.{camera}": PolicyFeature(type=FeatureType.VISUAL, shape=LIBERO_IMAGE_SHAPE)
        for camera in LIBERO_CAMERAS
    }
    config.input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(LIBERO_STATE_DIM,))
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(LIBERO_ACTION_DIM,))}
    config.control_mode = "end_effector"
    config.use_relative_actions = False
    config.action_feature_names = None
    config.normalization_mapping = {
        "VISUAL": NormalizationMode.IDENTITY,
        "STATE": NormalizationMode.MEAN_STD,
        "ACTION": NormalizationMode.MEAN_STD,
    }

    policy = PelicanVLA07Policy(config)
    state_dict = load_file(args.src / "model.safetensors")
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(converter.DROPPED_PREFIXES)}
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    missing = [key for key in missing if not key.endswith("language_model.embed_tokens.weight")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    logging.info("Loaded %d tensors from %s", len(state_dict), args.src)

    preprocessor, postprocessor = make_pelicanvla_07_pre_post_processors(config)
    policy.save_pretrained(args.dst)
    preprocessor.save_pretrained(args.dst)
    postprocessor.save_pretrained(args.dst)
    logging.info("Wrote %s", args.dst)


if __name__ == "__main__":
    main()
