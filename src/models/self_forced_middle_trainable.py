# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch.nn as nn


def _set_requires_grad(module: nn.Module | None, requires_grad: bool) -> None:
    if module is None:
        return
    for parameter in module.parameters():
        parameter.requires_grad = requires_grad


def _get_agent_encoder(model: nn.Module) -> nn.Module | None:
    return getattr(model, "agent_encoder", None)


def _get_flow_decoder(model: nn.Module) -> nn.Module | None:
    agent_encoder = _get_agent_encoder(model)
    if agent_encoder is None:
        return None
    return getattr(agent_encoder, "flow_decoder", None)


def _iter_last_context_blocks(agent_encoder: nn.Module | None) -> Iterable[nn.Module]:
    if agent_encoder is None:
        return
    for layer_group_name in ("t_attn_layers", "pt2a_attn_layers", "a2a_attn_layers"):
        layer_group = getattr(agent_encoder, layer_group_name, None)
        if layer_group is not None and len(layer_group) > 0:
            yield layer_group[-1]


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def collect_trainable_parameter_names(model: nn.Module) -> Tuple[str, ...]:
    return tuple(
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    )


def apply_self_forced_middle_trainable(model: nn.Module) -> Dict[str, int]:
    """Train only the Flow decoder and final agent-context blocks."""
    _set_requires_grad(model, False)
    _set_requires_grad(_get_flow_decoder(model), True)
    for context_block in _iter_last_context_blocks(_get_agent_encoder(model)):
        _set_requires_grad(context_block, True)

    trainable_parameters = count_trainable_parameters(model)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    return {
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": total_parameters - trainable_parameters,
    }
