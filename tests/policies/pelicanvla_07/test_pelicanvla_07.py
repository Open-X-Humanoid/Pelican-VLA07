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

"""PelicanVLA-0.7 on a tiny randomly initialized Qwen3.5.

The backbone keeps the real layer layout (gated-delta-net layers interleaved with gated full
attention, multimodal RoPE, a vision tower) at a few thousand parameters per layer. The real
Qwen3.5 tokenizer and image processor are needed because the action tokens are pinned to ids
that only exist on top of its vocabulary; only those files are fetched, not the weights. Set
`LEROBOT_TEST_QWEN35_PATH` to a local Qwen3.5 snapshot to run offline.
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from transformers.models.qwen3_5 import Qwen3_5Config  # noqa: E402

from lerobot.configs import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pelicanvla_07 import PelicanVLA07Config  # noqa: E402
from lerobot.policies.pelicanvla_07.action_tokens import BOT_TOKEN  # noqa: E402
from lerobot.policies.pelicanvla_07.modeling_pelicanvla_07 import (  # noqa: E402
    PelicanVLA07Policy,
    masked_action_loss,
    pad_vector,
)
from lerobot.policies.pelicanvla_07.processor_pelicanvla_07 import (  # noqa: E402
    discretize_state,
    make_pelicanvla_07_pre_post_processors,
)
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402
from tests.utils import DEVICE  # noqa: E402

QWEN35_SOURCE = os.environ.get("LEROBOT_TEST_QWEN35_PATH", "Qwen/Qwen3.5-2B")
PROCESSOR_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
]

CAMERA = "observation.images.cam_head"
STATE_DIM = 4
ACTION_NAMES = ["joint_1", "joint_2", "joint_3", "gripper"]
CHUNK_SIZE = 4
BATCH_SIZE = 2


def _processor_files_dir() -> Path:
    if Path(QWEN35_SOURCE).is_dir():
        return Path(QWEN35_SOURCE)
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(QWEN35_SOURCE, allow_patterns=PROCESSOR_FILES))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qwen3.5 tokenizer unavailable ({exc}); set LEROBOT_TEST_QWEN35_PATH")


@pytest.fixture(scope="module")
def tiny_vlm_dir(tmp_path_factory) -> str:
    src = _processor_files_dir()
    dst = tmp_path_factory.mktemp("tiny_qwen3_5")
    for name in PROCESSOR_FILES:
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    Qwen3_5Config(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "vocab_size": 248320,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 64,
        },
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        tie_word_embeddings=True,
    ).save_pretrained(dst)
    return str(dst)


def make_config(vlm_dir: str) -> PelicanVLA07Config:
    return PelicanVLA07Config(
        vlm_model_name_or_path=vlm_dir,
        load_vlm_weights=False,
        action_expert_hidden_size=32,
        action_expert_intermediate_size=64,
        dtype="float32",
        chunk_size=CHUNK_SIZE,
        n_action_steps=CHUNK_SIZE,
        max_state_dim=8,
        max_action_dim=8,
        num_inference_steps=2,
        image_resolution=(48, 64),
        num_bot_tokens=4,
        max_prompt_length=200,
        use_relative_actions=True,
        action_feature_names=ACTION_NAMES,
        device=DEVICE,
        input_features={
            CAMERA: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(len(ACTION_NAMES),))},
    )


def make_stats() -> dict[str, dict[str, torch.Tensor]]:
    return {
        OBS_STATE: {"mean": torch.full((STATE_DIM,), 0.1), "std": torch.full((STATE_DIM,), 0.5)},
        ACTION: {
            "mean": torch.full((len(ACTION_NAMES),), -0.1),
            "std": torch.full((len(ACTION_NAMES),), 2.0),
        },
    }


def make_raw_batch() -> dict:
    gen = torch.Generator().manual_seed(0)
    return {
        CAMERA: torch.rand(BATCH_SIZE, 3, 120, 160, generator=gen),
        OBS_STATE: torch.randn(BATCH_SIZE, STATE_DIM, generator=gen),
        ACTION: torch.randn(BATCH_SIZE, CHUNK_SIZE, len(ACTION_NAMES), generator=gen),
        "action_is_pad": torch.tensor([[False] * CHUNK_SIZE, [False, False, True, True]]),
        "task": ["fold the towel", "hang the shirt"],
    }


@pytest.fixture(scope="module")
def policy_and_processors(tiny_vlm_dir):
    torch.manual_seed(0)
    config = make_config(tiny_vlm_dir)
    policy = PelicanVLA07Policy(config)
    preprocessor, postprocessor = make_pelicanvla_07_pre_post_processors(config, make_stats())
    return policy, preprocessor, postprocessor


def test_discretize_state_bins():
    state = torch.tensor([[-3.0, 0.0, 3.0, 10.0]])
    bins = discretize_state(state, max_state_dim=6)
    np.testing.assert_array_equal(bins, [[0, 128, 255, 255, 128, 128]])


def test_masked_action_loss_skips_padding():
    losses = torch.ones(2, 3, 5)
    losses[:, :, 2:] = 100.0  # padded dimensions
    losses[1, 2] = 100.0  # a padded timestep
    valid_time = torch.tensor([[True, True, True], [True, True, False]])
    per_sample, has_target = masked_action_loss(losses, valid_time, action_dim=2)
    torch.testing.assert_close(per_sample, torch.ones(2))
    assert has_target.all()


def test_preprocessor_builds_prompt_and_relative_actions(policy_and_processors):
    _, preprocessor, _ = policy_and_processors
    raw = make_raw_batch()
    batch = preprocessor({k: v.clone() if torch.is_tensor(v) else v for k, v in raw.items()})

    tokenizer = preprocessor.steps[4]._processor.tokenizer
    bot_id = tokenizer.convert_tokens_to_ids(BOT_TOKEN)
    input_ids = batch["observation.input_ids"].cpu()
    assert input_ids.shape == (BATCH_SIZE, 204)
    assert ((input_ids == bot_id).sum(dim=1) == 4).all()
    text = tokenizer.decode(input_ids[0][batch["observation.attention_mask"][0].cpu().bool()])
    assert "Task: fold the towel; Control Mode: <joint>; State: " in text
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n" + BOT_TOKEN * 4)

    stats = make_stats()
    expected = raw[ACTION].clone()
    expected[..., :3] -= raw[OBS_STATE][:, None, :3]  # the gripper stays absolute
    expected = (expected - stats[ACTION]["mean"]) / (stats[ACTION]["std"] + 1e-6)
    torch.testing.assert_close(batch[ACTION].cpu(), expected)


def test_forward_backward(policy_and_processors):
    policy, preprocessor, _ = policy_and_processors
    policy.train()
    batch = preprocessor(make_raw_batch())
    loss, loss_dict = policy.forward(batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert loss_dict["loss_action"] == pytest.approx(loss.item())
    loss.backward()
    model = policy.model
    for name, param in {
        "bot_embeds": model.bot_embeds,
        "action_in_proj": model.action_in_proj.weight,
        "vision tower": model.qwen3_5_with_expert.visual.patch_embed.proj.weight,
        "VLM linear attention": model.qwen3_5_with_expert.language_model.layers[
            0
        ].linear_attn.in_proj_qkv.weight,
        "expert full attention": model.qwen3_5_with_expert.action_expert.layers[3].self_attn.q_proj.weight,
    }.items():
        assert param.grad is not None and param.grad.abs().sum() > 0, name
    policy.zero_grad(set_to_none=True)

    per_sample, _ = policy.forward(batch, reduction="none")
    assert per_sample.shape == (BATCH_SIZE,)


def test_cached_inference_matches_joint_forward(policy_and_processors):
    """The sampler's prefix KV cache must reproduce the velocity of the training forward."""
    policy, preprocessor, _ = policy_and_processors
    policy.eval()
    model = policy.model
    batch = preprocessor(make_raw_batch())
    pixel_values, image_grid_thw, lang_tokens, lang_masks, state = policy._prepare_inputs(batch)
    gen = torch.Generator().manual_seed(1)
    x_t = torch.randn(BATCH_SIZE, CHUNK_SIZE, 8, generator=gen).to(state.device)
    time = torch.tensor([0.3, 0.8], device=state.device)

    with torch.no_grad():
        joint = model.predict_velocity(
            pixel_values, image_grid_thw, lang_tokens, lang_masks, state, x_t, time
        )

        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            pixel_values, image_grid_thw, lang_tokens, lang_masks
        )
        from lerobot.policies.pelicanvla_07.modeling_pelicanvla_07 import make_att_2d_masks

        position_ids = model.get_position_ids(lang_tokens, image_grid_thw, lang_masks)
        cache = model.qwen3_5_with_expert.forward_prefix(
            prefix_embs,
            model._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks, prefix_att_masks)),
            position_ids,
            prefix_pad_masks,
        )
        cached = model.denoise_step(
            state,
            prefix_pad_masks,
            cache,
            position_ids.max(dim=-1, keepdim=True).values,
            x_t,
            time,
            model._blocked_prefix_mask(lang_tokens),
        )
    torch.testing.assert_close(cached, joint, atol=1e-4, rtol=1e-4)


def test_select_action_and_postprocess(policy_and_processors):
    policy, preprocessor, postprocessor = policy_and_processors
    policy.reset()
    raw = make_raw_batch()
    batch = preprocessor({k: v for k, v in raw.items() if k not in (ACTION, "action_is_pad")})

    chunk = policy.predict_action_chunk(batch)
    assert chunk.shape == (BATCH_SIZE, CHUNK_SIZE, len(ACTION_NAMES))
    action = policy.select_action(batch)
    assert action.shape == (BATCH_SIZE, len(ACTION_NAMES))
    assert len(policy._action_queue) == CHUNK_SIZE - 1

    absolute = postprocessor(chunk)
    assert absolute.shape == chunk.shape and torch.isfinite(absolute).all()


def test_save_and_reload(policy_and_processors, tmp_path):
    policy, preprocessor, _ = policy_and_processors
    policy.eval()
    batch = preprocessor({k: v for k, v in make_raw_batch().items() if k not in (ACTION, "action_is_pad")})
    noise = torch.randn(BATCH_SIZE, CHUNK_SIZE, 8, device=batch[OBS_STATE].device)

    def sample(p):
        with torch.no_grad():
            return p.model.sample_actions(*p._prepare_inputs(batch), action_dim=p.action_dim, noise=noise)

    policy.save_pretrained(tmp_path)
    reloaded = PelicanVLA07Policy.from_pretrained(tmp_path)
    reloaded.eval()
    torch.testing.assert_close(sample(reloaded), sample(policy))
    tied = reloaded.model.qwen3_5_with_expert.qwen3_5
    assert tied.lm_head.weight.data_ptr() == tied.get_input_embeddings().weight.data_ptr()


def test_save_does_not_reload_vlm_weights(policy_and_processors, tmp_path):
    """A saved checkpoint carries the VLM weights, so its config must not fetch them again."""
    policy, _, _ = policy_and_processors
    policy.config.load_vlm_weights = True
    try:
        policy.save_pretrained(tmp_path)
        assert policy.config.load_vlm_weights is True
    finally:
        policy.config.load_vlm_weights = False
    assert json.loads((tmp_path / "config.json").read_text())["load_vlm_weights"] is False


def test_validate_features_requires_an_image(tiny_vlm_dir):
    config = make_config(tiny_vlm_dir)
    config.input_features = {OBS_STATE: config.input_features[OBS_STATE]}
    with pytest.raises(ValueError, match="at least one image"):
        config.validate_features()


def test_config_accepts_legacy_empty_cameras(tiny_vlm_dir, tmp_path):
    from lerobot.configs import PreTrainedConfig

    make_config(tiny_vlm_dir)._save_pretrained(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["empty_cameras"] = 0
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert PreTrainedConfig.from_pretrained(tmp_path).empty_cameras == 0

    with pytest.raises(ValueError, match="empty cameras"):
        PelicanVLA07Config(empty_cameras=1)


def test_pad_vector():
    assert pad_vector(torch.ones(2, 3), 5).shape == (2, 5)
    assert pad_vector(torch.ones(2, 6), 5).shape == (2, 6)
