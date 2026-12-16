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

"""Vocabulary extensions PelicanVLA-0.7 makes to the Qwen3.5 tokenizer.

The pretrain registered 2048 FAST action tokens at fixed ids and then one bottleneck token on
top of them. The action tokens are not used by the flow-matching policy, but they have to be
registered all the same: they fix the id of the bottleneck token and the vocabulary size of
the pretrained embedding matrix.
"""

import torch
from torch import nn

ACTION_TOKEN_MIN = 248077
ACTION_TOKEN_MAX = 250124
NUM_ACTION_TOKENS = ACTION_TOKEN_MAX - ACTION_TOKEN_MIN + 1

BOT_TOKEN = "<|bot|>"  # nosec B105


def get_action_tokens() -> list[str]:
    """Names of the FAST action tokens, in id order."""
    return [f"<robot_action_{i}>" for i in range(NUM_ACTION_TOKENS)]


def _register_action_tokens(tokenizer) -> int:
    """Add the action tokens unless the tokenizer already has them; return how many were added."""
    names = get_action_tokens()
    vocab = tokenizer.get_vocab()
    present = sum(name in vocab for name in names)
    if present == len(names):
        return 0
    if present:
        raise ValueError(f"Qwen3.5 tokenizer holds {present} of the {len(names)} robot action tokens.")
    return tokenizer.add_special_tokens({"additional_special_tokens": names})


def _check_action_block(tokenizer) -> None:
    """Raise unless token `i` of the action block sits at id `ACTION_TOKEN_MIN + i`."""
    for offset, name in enumerate(get_action_tokens()):
        token_id = tokenizer.convert_tokens_to_ids(name)
        if token_id != ACTION_TOKEN_MIN + offset:
            raise ValueError(
                f"{name} is at id {token_id}, expected {ACTION_TOKEN_MIN + offset}: the action block "
                f"has to occupy [{ACTION_TOKEN_MIN}, {ACTION_TOKEN_MAX}]."
            )


def _grow_vocab(model: nn.Module, rows: int) -> None:
    """Resize the embedding tables of `model` to `rows`; new rows start at the mean of the old ones."""
    old_rows = model.get_input_embeddings().weight.shape[0]
    if rows <= old_rows:
        return
    model.resize_token_embeddings(rows, mean_resizing=False)

    tables = {id(model.get_input_embeddings().weight): model.get_input_embeddings().weight}
    head = getattr(model, "lm_head", None)
    if head is not None and head.weight.shape[0] == rows:
        tables.setdefault(id(head.weight), head.weight)
    with torch.no_grad():
        for table in tables.values():
            table[old_rows:] = table[:old_rows].mean(dim=0)

    model.config.vocab_size = rows
    if hasattr(model.config, "text_config"):
        model.config.text_config.vocab_size = rows


def ensure_action_tokens(tokenizer, model: nn.Module | None = None) -> None:
    """Register the FAST action tokens at their fixed ids and grow `model`'s vocabulary to match.

    The pretrain appended a full block of rows to the embedding matrix, padding included, rather
    than growing it to the tokenizer length. A model whose matrix still ends inside the action
    range gets that block here, so its shape matches the checkpoint.
    """
    added = _register_action_tokens(tokenizer)
    _check_action_block(tokenizer)
    if model is None:
        return

    old_rows = model.get_input_embeddings().weight.shape[0]
    block = added or (NUM_ACTION_TOKENS if old_rows <= ACTION_TOKEN_MAX else 0)
    _grow_vocab(model, max(len(tokenizer), ACTION_TOKEN_MAX + 1, old_rows + block))


def ensure_bot_token(tokenizer, model: nn.Module | None = None) -> int:
    """Register the bottleneck token after the action block and return its id.

    One id serves every bottleneck slot: the slots are told apart by `PelicanVLA07.bot_embeds`,
    which overwrites this row per position.
    """
    if BOT_TOKEN not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": [BOT_TOKEN]})
    bot_token_id = tokenizer.convert_tokens_to_ids(BOT_TOKEN)
    if bot_token_id <= ACTION_TOKEN_MAX:
        raise ValueError(
            f"{BOT_TOKEN} is at id {bot_token_id}, inside the action block "
            f"[{ACTION_TOKEN_MIN}, {ACTION_TOKEN_MAX}]; register it after the action tokens."
        )
    if model is not None:
        _grow_vocab(model, max(len(tokenizer), bot_token_id + 1))
    return bot_token_id
