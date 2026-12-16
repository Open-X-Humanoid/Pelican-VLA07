#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
# Copyright 2026 WFM System Group, Beijing Innovation Center of Humanoid Robotics (X-Humanoid). All rights reserved.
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

"""PelicanVLA-0.7: a Qwen3.5 VLM with a flow-matching action expert.

The action expert is a narrower Qwen3.5 text stack with the same layer layout as the VLM
(gated-delta-net linear attention interleaved with full attention). The VLM encodes the prefix
and keeps the post-RoPE keys and values of its full-attention layers; at each of those layers the
expert's queries then attend to the prefix keys/values followed by its own, while
linear-attention layers run on the suffix alone. The prefix never reads the suffix, so training
and inference share this two-stage path.

The forward passes call the Qwen3.5 attention helpers (`eager_attention_forward`,
`apply_rotary_pos_emb`, `repeat_kv`) and layer attributes directly, so they are tied to the
transformers range pinned by the `transformers-dep` extra.
"""

import math
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.utils.constants import ACTION, OBS_PREFIX, OBS_STATE, OPENPI_ATTENTION_MASK_VALUE
from lerobot.utils.import_utils import _transformers_available, require_package

from ..pretrained import PreTrainedPolicy
from .action_tokens import ensure_action_tokens, ensure_bot_token
from .configuration_pelicanvla_07 import PelicanVLA07Config

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.auto import CONFIG_MAPPING
    from transformers.models.qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextModel,
        modeling_qwen3_5,
    )
else:
    AutoConfig = None
    AutoTokenizer = None
    CONFIG_MAPPING = None
    Qwen3_5ForConditionalGeneration = None
    Qwen3_5TextModel = None
    modeling_qwen3_5 = None

ACTION_IS_PAD = f"{ACTION}_is_pad"
OBS_PIXEL_VALUES = f"{OBS_PREFIX}pixel_values"
OBS_IMAGE_GRID_THW = f"{OBS_PREFIX}image_grid_thw"
OBS_INPUT_IDS = f"{OBS_PREFIX}input_ids"
OBS_ATTENTION_MASK = f"{OBS_PREFIX}attention_mask"


def get_safe_dtype(target_dtype: torch.dtype, device_type: str) -> torch.dtype:
    """Downgrade dtypes the device cannot run: float64 on MPS, bfloat16 on CPU."""
    if device_type == "mps" and target_dtype == torch.float64:
        return torch.float32
    if device_type == "cpu" and target_dtype == torch.bfloat16:
        return torch.float32
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: Tensor, dimension: int, min_period: float, max_period: float, device: torch.device
) -> Tensor:
    """Sine-cosine positional embedding of scalar positions, `[B]` to `[B, dimension]`."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha: float, beta: float, bsize: int, device: torch.device) -> Tensor:
    """Draw `bsize` samples from Beta(alpha, beta) on `device`."""
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    return torch.distributions.Beta(alpha_t, beta_t).sample((bsize,))


def make_att_2d_masks(pad_masks: Tensor, att_masks: Tensor) -> Tensor:
    """Block-causal mask from big_vision: a position attends to every earlier block and its own."""
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def pad_vector(vector: Tensor, new_dim: int) -> Tensor:
    """Zero-pad the last dimension of `vector` to `new_dim` (returned unchanged if already wider)."""
    if vector.shape[-1] >= new_dim:
        return vector
    return F.pad(vector, (0, new_dim - vector.shape[-1]))


def masked_action_loss(losses: Tensor, valid_time: Tensor | None, action_dim: int) -> tuple[Tensor, Tensor]:
    """Per-sample flow-matching MSE over the supervised entries of `[B, chunk, max_action_dim]`.

    Timesteps past the end of the episode and the zero-padded dimensions beyond `action_dim` are
    placeholders, not targets. Returns the per-sample loss and which samples had anything to score.
    """
    valid = torch.zeros_like(losses, dtype=torch.bool)
    valid[..., :action_dim] = True
    if valid_time is not None:
        valid = valid & valid_time[:, :, None]
    weight = valid.to(losses.dtype)
    count = weight.flatten(1).sum(dim=1)
    per_sample = (losses * weight).flatten(1).sum(dim=1) / count.clamp(min=1.0)
    return per_sample, count > 0


def hold_unfilled_dims(v_t: Tensor, noise: Tensor, action_dim: int) -> Tensor:
    """Use the closed-form velocity `noise - 0` on the padded action dimensions.

    Training never scores those dimensions, so the expert's velocity there is untrained, and
    integrating it would let them drift and feed the drift back through `action_in_proj`.
    """
    if action_dim >= v_t.shape[-1]:
        return v_t
    return torch.cat([v_t[..., :action_dim], noise[..., action_dim:].to(v_t.dtype)], dim=-1)


def _full_attention_qkv(
    layer: nn.Module, hidden_states: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[int, ...]]:
    """Project `hidden_states` to the gated Qwen3.5 attention's query, key, value and output gate."""
    attn = layer.self_attn
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    query, gate = torch.chunk(attn.q_proj(hidden_states).view(*input_shape, -1, attn.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query = attn.q_norm(query.view(hidden_shape)).transpose(1, 2)
    key = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    return query, key, value, gate, input_shape


def _attend(
    attn_layer: nn.Module, query: Tensor, key: Tensor, value: Tensor, mask: Tensor, use_sdpa: bool
) -> Tensor:
    """Attention over `[B, H, L, D]` inputs, returning `[B, L, H, D]`."""
    if use_sdpa:
        key = modeling_qwen3_5.repeat_kv(key, attn_layer.num_key_value_groups)
        value = modeling_qwen3_5.repeat_kv(value, attn_layer.num_key_value_groups)
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask.to(query.dtype), scale=attn_layer.scaling
        )
        return out.transpose(1, 2).contiguous()
    out, _ = modeling_qwen3_5.eager_attention_forward(attn_layer, query, key, value, mask, attn_layer.scaling)
    return out


def _mlp_residual(layer: nn.Module, hidden_states: Tensor) -> Tensor:
    """Post-attention norm and MLP of a Qwen3.5 decoder layer, with the residual connection."""
    residual = hidden_states
    hidden_states = layer.post_attention_layernorm(hidden_states)
    if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
        hidden_states = hidden_states.to(dtype=torch.bfloat16)
    return residual + layer.mlp(hidden_states)


def _prefix_layer(
    layer: nn.Module,
    hidden_states: Tensor,
    cos: Tensor,
    sin: Tensor,
    attention_mask: Tensor,
    pad_masks: Tensor,
    use_sdpa: bool,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
    """One VLM layer over the prefix: the new hidden states and, for full attention, its keys/values."""
    residual = hidden_states
    hidden_states = layer.input_layernorm(hidden_states)
    if layer.layer_type == "linear_attention":
        hidden_states = layer.linear_attn(
            hidden_states=hidden_states, cache_params=None, attention_mask=pad_masks
        )
        return _mlp_residual(layer, residual + hidden_states), None
    attn = layer.self_attn
    query, key, value, gate, input_shape = _full_attention_qkv(layer, hidden_states)
    query, key = modeling_qwen3_5.apply_rotary_pos_emb(query, key, cos, sin)
    out = _attend(attn, query, key, value, attention_mask, use_sdpa)
    out = out.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
    return _mlp_residual(layer, residual + attn.o_proj(out)), (key, value)


def _suffix_layer(
    layer: nn.Module,
    hidden_states: Tensor,
    cos: Tensor,
    sin: Tensor,
    attention_mask: Tensor,
    prefix_kv: tuple[Tensor, Tensor] | None,
    use_sdpa: bool,
) -> Tensor:
    """One expert layer over the suffix; full attention reads the prefix keys/values before its own."""
    residual = hidden_states
    hidden_states = layer.input_layernorm(hidden_states)
    if layer.layer_type == "linear_attention":
        hidden_states = layer.linear_attn(hidden_states=hidden_states, cache_params=None)
        return _mlp_residual(layer, residual + hidden_states)
    if prefix_kv is None:
        raise ValueError("A full-attention expert layer needs the prefix keys/values of its VLM layer")
    attn = layer.self_attn
    query, key, value, gate, input_shape = _full_attention_qkv(layer, hidden_states)
    query, key = modeling_qwen3_5.apply_rotary_pos_emb(query, key, cos, sin)
    key = torch.cat([prefix_kv[0], key], dim=2)
    value = torch.cat([prefix_kv[1], value], dim=2)
    out = _attend(attn, query, key, value, attention_mask, use_sdpa)
    out = out.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
    return _mlp_residual(layer, residual + attn.o_proj(out))


class PelicanVLA07WithExpertModel(nn.Module):
    """The Qwen3.5 VLM and the action expert that runs alongside it."""

    def __init__(self, config: PelicanVLA07Config):
        super().__init__()
        vlm_path = config.vlm_model_name_or_path
        if config.load_vlm_weights:
            self.qwen3_5 = Qwen3_5ForConditionalGeneration.from_pretrained(vlm_path)
        else:
            self.qwen3_5 = Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(vlm_path))
        tokenizer = AutoTokenizer.from_pretrained(vlm_path)
        ensure_action_tokens(tokenizer, self.qwen3_5)
        # After the action tokens, never before: they are pinned to a fixed id range.
        self.bot_token_id = ensure_bot_token(tokenizer, self.qwen3_5) if config.use_bot_tokens else None

        text_config = self.qwen3_5.config.text_config
        expert_config = CONFIG_MAPPING["qwen3_5_text"]()
        expert_config.head_dim = text_config.head_dim
        expert_config.hidden_size = config.action_expert_hidden_size
        expert_config.intermediate_size = config.action_expert_intermediate_size
        expert_config.num_attention_heads = text_config.num_attention_heads
        expert_config.num_key_value_heads = text_config.num_key_value_heads
        expert_config.num_hidden_layers = text_config.num_hidden_layers
        expert_config.max_position_embeddings = text_config.max_position_embeddings
        expert_config.rope_parameters = text_config.rope_parameters
        expert_config.rms_norm_eps = text_config.rms_norm_eps
        expert_config.layer_types = text_config.layer_types
        expert_config.linear_conv_kernel_dim = text_config.linear_conv_kernel_dim
        expert_config.linear_key_head_dim = text_config.linear_key_head_dim
        expert_config.linear_value_head_dim = text_config.linear_value_head_dim
        expert_config.linear_num_key_heads = text_config.linear_num_key_heads
        expert_config.linear_num_value_heads = text_config.linear_num_value_heads
        self.action_expert = Qwen3_5TextModel(config=expert_config)
        self.action_expert.embed_tokens = None

        self.gradient_checkpointing = False
        self._set_precision(config.dtype)

    @property
    def language_model(self) -> nn.Module:
        """The Qwen3.5 text stack of the VLM."""
        return self.qwen3_5.model.language_model

    @property
    def visual(self) -> nn.Module:
        """The Qwen3.5 vision tower."""
        return self.qwen3_5.model.visual

    def _set_precision(self, precision: str) -> None:
        """Cast to `precision`; in bfloat16 the layer norms stay in float32."""
        if precision == "float32":
            self.to(dtype=torch.float32)
            return
        self.to(dtype=torch.bfloat16)
        keep_float32 = ("input_layernorm", "post_attention_layernorm", "model.norm")
        for name, param in self.named_parameters():
            if any(selector in name for selector in keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def _run_layer(self, func, *args):
        """Call a per-layer function, recomputing it in the backward pass under gradient checkpointing."""
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False
            )
        return func(*args)

    def forward_prefix(
        self,
        prefix_embs: Tensor,
        attention_mask: Tensor,
        position_ids: Tensor,
        pad_masks: Tensor,
        use_sdpa: bool = False,
    ) -> list[tuple[Tensor, Tensor] | None]:
        """Run the VLM over the prefix and return the post-RoPE keys/values of its attention layers.

        Linear-attention layers get no entry: the expert runs them on the suffix alone.
        """
        hidden_states = prefix_embs
        cos, sin = self.language_model.rotary_emb(hidden_states, position_ids)
        cache: list[tuple[Tensor, Tensor] | None] = []
        for layer in self.language_model.layers:
            hidden_states, kv = self._run_layer(
                _prefix_layer, layer, hidden_states, cos, sin, attention_mask, pad_masks, use_sdpa
            )
            cache.append(kv)
        return cache

    def forward_suffix(
        self,
        suffix_embs: Tensor,
        attention_mask: Tensor,
        position_ids: Tensor,
        prefix_cache: list[tuple[Tensor, Tensor] | None],
        use_sdpa: bool = False,
    ) -> Tensor:
        """Run the expert over the suffix, reading (never extending) the prefix keys/values."""
        hidden_states = suffix_embs
        cos, sin = self.action_expert.rotary_emb(hidden_states, position_ids)
        for layer, prefix_kv in zip(self.action_expert.layers, prefix_cache, strict=True):
            hidden_states = self._run_layer(
                _suffix_layer, layer, hidden_states, cos, sin, attention_mask, prefix_kv, use_sdpa
            )
        return self.action_expert.norm(hidden_states)


class PelicanVLA07(nn.Module):
    """Prefix/suffix embedding, the flow-matching loss and the sampler."""

    def __init__(self, config: PelicanVLA07Config):
        super().__init__()
        self.config = config
        self.qwen3_5_with_expert = PelicanVLA07WithExpertModel(config)
        lm_hidden = self.qwen3_5_with_expert.qwen3_5.config.text_config.hidden_size

        # One learned vector per bottleneck slot. The prompt marks the slots with a single
        # repeated token id, so without these all slots would enter the LM as the same embedding.
        self.bot_embeds = None
        if config.bot_len:
            self.bot_embeds = nn.Parameter(torch.randn(config.bot_len, lm_hidden) * 0.02)

        expert_hidden = config.action_expert_hidden_size
        self.action_in_proj = nn.Linear(config.max_action_dim, expert_hidden)
        self.action_out_proj = nn.Linear(expert_hidden, config.max_action_dim)
        if not config.tokenize_state:
            self.state_proj = nn.Linear(config.max_state_dim, expert_hidden)
        self.action_time_mlp_in = nn.Linear(2 * expert_hidden, expert_hidden)
        self.action_time_mlp_out = nn.Linear(expert_hidden, expert_hidden)

        self.set_requires_grad()

    def set_requires_grad(self) -> None:
        """Freeze the vision tower or the whole VLM according to the config."""
        if self.config.freeze_vision_encoder:
            self.qwen3_5_with_expert.visual.eval()
            self.qwen3_5_with_expert.visual.requires_grad_(False)
        if self.config.train_expert_only:
            self.qwen3_5_with_expert.qwen3_5.eval()
            self.qwen3_5_with_expert.qwen3_5.requires_grad_(False)

    def train(self, mode: bool = True):
        """Set the training mode, keeping frozen sub-modules in eval mode."""
        super().train(mode)
        if self.config.freeze_vision_encoder:
            self.qwen3_5_with_expert.visual.eval()
        if self.config.train_expert_only:
            self.qwen3_5_with_expert.qwen3_5.eval()
        return self

    def gradient_checkpointing_enable(self) -> None:
        """Recompute activations in the backward pass to save memory."""
        self.qwen3_5_with_expert.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        """Turn gradient checkpointing off."""
        self.qwen3_5_with_expert.gradient_checkpointing = False

    def _apply_checkpoint(self, func, *args):
        """Run `func`, under gradient checkpointing when it is enabled and the model is training."""
        if self.qwen3_5_with_expert.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False
            )
        return func(*args)

    @staticmethod
    def _prepare_attention_masks_4d(att_2d_masks: Tensor) -> Tensor:
        """Turn a boolean `[B, L, L]` mask into an additive `[B, 1, L, L]` mask."""
        return torch.where(att_2d_masks[:, None, :, :], 0.0, OPENPI_ATTENTION_MASK_VALUE)

    def _blocked_prefix_mask(self, lang_tokens: Tensor) -> Tensor | None:
        """Prefix positions the expert may not read: everything but the bottleneck slots."""
        if self.config.use_bot_tokens and self.config.action_attend_bot_only:
            return lang_tokens != self.qwen3_5_with_expert.bot_token_id
        return None

    def sample_noise(self, shape: tuple[int, ...], device: torch.device) -> Tensor:
        """Standard-normal noise in float32."""
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize: int, device: torch.device) -> Tensor:
        """Sample flow-matching times from the scaled and offset Beta distribution of the config."""
        time_beta = sample_beta(
            self.config.time_sampling_beta_alpha, self.config.time_sampling_beta_beta, bsize, device
        )
        time = time_beta * self.config.time_sampling_scale + self.config.time_sampling_offset
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, pixel_values: Tensor, image_grid_thw: Tensor, lang_tokens: Tensor, lang_masks: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Embed the prompt with the image tokens and bottleneck slots filled in.

        The prefix is plain causal, matching the decoder-only regime Qwen3.5 was pretrained in.
        """
        vlm = self.qwen3_5_with_expert.qwen3_5
        image_embs = self.qwen3_5_with_expert.visual(
            pixel_values.view(-1, pixel_values.shape[-1]), image_grid_thw.view(-1, 3)
        ).pooler_output

        embs = vlm.get_input_embeddings()(lang_tokens)
        bsize, seq_len, hidden = embs.shape
        embs = embs.view(-1, hidden)
        flat_tokens = lang_tokens.view(-1)
        embs[flat_tokens == vlm.config.image_token_id] = image_embs.to(embs.dtype)
        if self.bot_embeds is not None:
            bot_positions = flat_tokens == self.qwen3_5_with_expert.bot_token_id
            found, expected = int(bot_positions.sum()), bsize * self.config.bot_len
            if found != expected:
                raise ValueError(
                    f"prefix carries {found} bottleneck tokens but {bsize} samples of "
                    f"{self.config.bot_len} slots need {expected}; every prompt has to end with the full block."
                )
            embs[bot_positions] = self.bot_embeds.to(embs.dtype).repeat(bsize, 1)
        embs = embs.view(bsize, seq_len, hidden)

        pad_masks = lang_masks.to(torch.bool)
        att_masks = pad_masks.clone()
        return embs, pad_masks, att_masks

    def get_position_ids(self, lang_tokens: Tensor, image_grid_thw: Tensor, lang_masks: Tensor) -> Tensor:
        """Qwen3.5 multimodal RoPE positions, `[3, B, L]`; padding sits at position 0."""
        vlm = self.qwen3_5_with_expert.qwen3_5
        mm_token_type_ids = (lang_tokens == vlm.config.image_token_id).to(torch.int)
        position_ids, _ = vlm.model.get_rope_index(
            lang_tokens,
            mm_token_type_ids,
            image_grid_thw=image_grid_thw.view(-1, 3),
            attention_mask=lang_masks.to(lang_tokens.dtype),
        )
        return position_ids

    def embed_suffix(
        self, state: Tensor, noisy_actions: Tensor, timestep: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Suffix: `[state]` (only without `tokenize_state`) then `chunk_size` action+time tokens."""
        embs, pad_masks, att_masks = [], [], []
        bsize = state.shape[0]

        if not self.config.tokenize_state:
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)
            state_emb = self._apply_checkpoint(self.state_proj, state)
            embs.append(state_emb[:, None, :])
            pad_masks.append(torch.ones(bsize, 1, dtype=torch.bool, device=state_emb.device))
            att_masks += [1]

        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=self.config.min_period,
            max_period=self.config.max_period,
            device=timestep.device,
        ).type(dtype=timestep.dtype)

        action_emb = self._apply_checkpoint(self.action_in_proj, noisy_actions)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)
        action_time_emb = self._apply_checkpoint(
            lambda x: self.action_time_mlp_out(F.silu(self.action_time_mlp_in(x))), action_time_emb
        )
        embs.append(action_time_emb)
        pad_masks.append(
            torch.ones(bsize, action_time_emb.shape[1], dtype=torch.bool, device=timestep.device)
        )
        att_masks += [1] + [0] * (self.config.chunk_size - 1)

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    def forward(
        self,
        pixel_values: Tensor,
        image_grid_thw: Tensor,
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        actions: Tensor,
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> Tensor:
        """Per-entry flow-matching MSE, `[B, chunk_size, max_action_dim]`."""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        v_t = self.predict_velocity(pixel_values, image_grid_thw, lang_tokens, lang_masks, state, x_t, time)
        return F.mse_loss(u_t, v_t, reduction="none")

    def predict_velocity(
        self,
        pixel_values: Tensor,
        image_grid_thw: Tensor,
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        x_t: Tensor,
        time: Tensor,
    ) -> Tensor:
        """Velocity at `(x_t, time)`, `[B, chunk_size, max_action_dim]`.

        The VLM encodes the prefix, then the expert runs over the suffix reading the prefix keys and
        values, the same path `sample_actions` takes. With `knowledge_insulation` those keys and
        values are detached, so the action loss does not reach the VLM.
        """
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            pixel_values, image_grid_thw, lang_tokens, lang_masks
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, time)

        if self.qwen3_5_with_expert.language_model.layers[0].mlp.up_proj.weight.dtype == torch.bfloat16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        prefix_len = prefix_pad_masks.shape[1]
        blocked = self._blocked_prefix_mask(lang_tokens)
        if blocked is not None:
            att_2d_masks[:, prefix_len:, :prefix_len] &= ~blocked[:, None, :]

        prefix_position_ids = self.get_position_ids(lang_tokens, image_grid_thw, lang_masks)
        max_prefix_position = prefix_position_ids.max(dim=-1, keepdim=True).values
        suffix_len = suffix_pad_masks.shape[1]
        suffix_position_ids = (
            torch.arange(1, suffix_len + 1).repeat(3, 1, 1).to(max_prefix_position) + max_prefix_position
        )
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, prefix_position_ids, suffix_position_ids):
            prefix_cache = self.qwen3_5_with_expert.forward_prefix(
                prefix_embs,
                att_2d_masks_4d[:, :, :prefix_len, :prefix_len],
                prefix_position_ids,
                prefix_pad_masks,
                use_sdpa=self.config.use_sdpa,
            )
            if self.config.knowledge_insulation:
                prefix_cache = [
                    None if kv is None else (kv[0].detach(), kv[1].detach()) for kv in prefix_cache
                ]
            return self.qwen3_5_with_expert.forward_suffix(
                suffix_embs,
                att_2d_masks_4d[:, :, prefix_len:],
                suffix_position_ids,
                prefix_cache,
                use_sdpa=self.config.use_sdpa,
            )

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, prefix_position_ids, suffix_position_ids
        )

        action_out = suffix_out[:, -self.config.chunk_size :].to(dtype=torch.float32)
        return self._apply_checkpoint(self.action_out_proj, action_out)

    @torch.no_grad()
    def sample_actions(
        self,
        pixel_values: Tensor,
        image_grid_thw: Tensor,
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        action_dim: int,
        noise: Tensor | None = None,
        num_steps: int | None = None,
    ) -> Tensor:
        """Integrate the velocity field from noise to actions with Euler steps, `[B, chunk_size, max_action_dim]`.

        The prefix is encoded once and its keys and values are reused by every step. The padded
        action dimensions beyond `action_dim` follow the closed-form velocity instead of the expert.
        """
        if num_steps is None:
            num_steps = self.config.num_inference_steps
        bsize = state.shape[0]
        device = state.device
        if noise is None:
            noise = self.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            pixel_values, image_grid_thw, lang_tokens, lang_masks
        )
        if self.qwen3_5_with_expert.language_model.layers[0].mlp.up_proj.weight.dtype == torch.bfloat16:
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = self.get_position_ids(lang_tokens, image_grid_thw, lang_masks)
        prefix_cache = self.qwen3_5_with_expert.forward_prefix(
            prefix_embs,
            self._prepare_attention_masks_4d(prefix_att_2d_masks),
            prefix_position_ids,
            prefix_pad_masks,
        )
        max_prefix_position = prefix_position_ids.max(dim=-1, keepdim=True).values
        blocked = self._blocked_prefix_mask(lang_tokens)

        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                prefix_cache,
                max_prefix_position,
                x_t.to(state.dtype),
                time.expand(bsize).to(state.dtype),
                blocked,
            )
            x_t = x_t + dt * hold_unfilled_dims(v_t, noise, action_dim)
            time += dt
        return x_t

    def denoise_step(
        self,
        state: Tensor,
        prefix_pad_masks: Tensor,
        prefix_cache: list[tuple[Tensor, Tensor] | None],
        max_prefix_position: Tensor,
        x_t: Tensor,
        timestep: Tensor,
        blocked_prefix_mask: Tensor | None,
    ) -> Tensor:
        """Velocity at `(x_t, timestep)` with the expert reading the cached prefix keys and values."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, timestep)
        expert_dtype = self.qwen3_5_with_expert.action_expert.layers[0].mlp.up_proj.weight.dtype
        suffix_embs = suffix_embs.to(dtype=expert_dtype)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size, prefix_len = prefix_pad_masks.shape
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        if blocked_prefix_mask is not None:
            full_att_2d_masks[:, :, :prefix_len] &= ~blocked_prefix_mask[:, None, :]

        position_ids = (
            torch.arange(1, suffix_len + 1).repeat(3, 1, 1).to(max_prefix_position) + max_prefix_position
        )
        suffix_out = self.qwen3_5_with_expert.forward_suffix(
            suffix_embs, self._prepare_attention_masks_4d(full_att_2d_masks), position_ids, prefix_cache
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :].to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)


class PelicanVLA07Policy(PreTrainedPolicy):
    """PelicanVLA-0.7 policy: Qwen3.5 VLM prefix, flow-matching action expert suffix."""

    config_class = PelicanVLA07Config
    name = "pelicanvla_07"

    def __init__(self, config: PelicanVLA07Config, **kwargs: Any):
        require_package("transformers", extra="pelicanvla_07")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = PelicanVLA07(config)
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.model.to(config.device)
        self.reset()

    def to(self, *args, **kwargs):
        """Move or cast the policy, keeping the action output projection in float32."""
        super().to(*args, **kwargs)
        self.model.action_out_proj.to(torch.float32)
        return self

    @property
    def action_dim(self) -> int:
        """Number of real (unpadded) action dimensions."""
        if self.config.output_features is None:
            raise ValueError("output_features must be set (validate_features) before using the policy")
        return self.config.output_features[ACTION].shape[0]

    def _save_pretrained(self, save_directory: Path) -> None:
        """Save the policy with `load_vlm_weights=False`: the checkpoint already carries the VLM weights."""
        load_vlm_weights = self.config.load_vlm_weights
        self.config.load_vlm_weights = False
        try:
            super()._save_pretrained(save_directory)
        finally:
            self.config.load_vlm_weights = load_vlm_weights

    def get_optim_params(self) -> dict:
        """All parameters, in a single group."""
        return self.parameters()

    def reset(self):
        """Clear the queue of pending actions."""
        self._action_queue = deque(maxlen=self.config.n_action_steps)

    def _prepare_inputs(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pick the processor outputs the model consumes and pad the state to `max_state_dim`."""
        return (
            batch[OBS_PIXEL_VALUES],
            batch[OBS_IMAGE_GRID_THW],
            batch[OBS_INPUT_IDS],
            batch[OBS_ATTENTION_MASK],
            pad_vector(batch[OBS_STATE], self.config.max_state_dim),
        )

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Return the next action, sampling a new chunk when the queue is empty."""
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        """Sample an action chunk `[B, chunk_size, action_dim]` in the normalized, possibly relative, action space."""
        self.eval()
        pixel_values, image_grid_thw, lang_tokens, lang_masks, state = self._prepare_inputs(batch)
        actions = self.model.sample_actions(
            pixel_values, image_grid_thw, lang_tokens, lang_masks, state, action_dim=self.action_dim
        )
        return actions[:, :, : self.action_dim]

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict]:
        """Flow-matching loss over the supervised action entries.

        Padded timesteps (`action_is_pad`) and padded action dimensions are not scored. With
        `reduction="none"` the per-sample loss `[B]` is returned instead of its mean.
        """
        pixel_values, image_grid_thw, lang_tokens, lang_masks, state = self._prepare_inputs(batch)
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        losses = self.model.forward(pixel_values, image_grid_thw, lang_tokens, lang_masks, state, actions)

        is_pad = batch.get(ACTION_IS_PAD)
        valid_time = None if is_pad is None else ~is_pad.to(torch.bool)
        per_sample, has_target = masked_action_loss(losses, valid_time, self.action_dim)

        if reduction == "none":
            loss_dict = {"loss_action": per_sample.mean().item()}
            return per_sample, loss_dict

        loss = per_sample[has_target].mean() if has_target.any() else losses.sum() * 0.0
        return loss, {"loss_action": loss.item()}
