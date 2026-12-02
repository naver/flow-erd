# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Deterministic continuous-agent fields stored in every SMART cache sample."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor

from src.common.geometry import wrap_angle


CONTINUOUS_AGENT_SHIFT = 5
FLOW_CONTEXT_TOKEN_COUNT = 18
FLOW_CONTEXT_CACHE_KEYS = (
    "ctx_fine_base_pos",
    "ctx_fine_base_heading",
    "ctx_fine_pos",
    "ctx_fine_heading",
    "ctx_fine_valid",
)


def clean_heading_dense(valid: Tensor, heading: Tensor) -> Tensor:
    """Suppress implausible heading jumps between consecutive valid states."""

    valid_pairs = valid[:, :-1] & valid[:, 1:]
    cleaned_steps = [heading[:, 0]]
    previous = heading[:, 0]
    for step in range(heading.shape[1] - 1):
        candidate = heading[:, step + 1]
        jump = torch.abs(wrap_angle(previous - candidate))
        cleaned = torch.where((jump > 1.5) & valid_pairs[:, step], previous, candidate)
        cleaned_steps.append(cleaned)
        previous = cleaned
    return torch.stack(cleaned_steps, dim=1)


def extrapolate_agent_to_previous_token_step(
    valid: Tensor,
    pos: Tensor,
    heading: Tensor,
    velocity: Tensor,
    *,
    shift: int = CONTINUOUS_AGENT_SHIFT,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Extend short initial histories to the preceding fixed 2 Hz boundary."""

    first_valid_step = torch.max(valid, dim=1).indices
    steps_to_fill = first_valid_step.remainder(shift)

    previous_token_step = 10 - shift
    if 0 <= previous_token_step < valid.shape[1]:
        needs_history_token = (first_valid_step == 10) & (~valid[:, previous_token_step])
        steps_to_fill = torch.where(
            needs_history_token,
            torch.full_like(steps_to_fill, shift),
            steps_to_fill,
        )

    step_index = torch.arange(valid.shape[1], device=valid.device).unsqueeze(0)
    fill_start = first_valid_step - steps_to_fill
    fill_mask = (
        (steps_to_fill > 0).unsqueeze(1)
        & (step_index >= fill_start.unsqueeze(1))
        & (step_index < first_valid_step.unsqueeze(1))
    )
    if not bool(fill_mask.any().item()):
        return valid, pos, heading, velocity

    agent_index, flat_step_index = fill_mask.nonzero(as_tuple=True)
    source_step = first_valid_step[agent_index]
    source_velocity = velocity[agent_index, source_step]

    valid[agent_index, flat_step_index] = True
    velocity[agent_index, flat_step_index] = source_velocity
    heading[agent_index, flat_step_index] = heading[agent_index, source_step]
    delta_step = (source_step - flat_step_index).to(dtype=pos.dtype).unsqueeze(-1)
    pos[agent_index, flat_step_index] = (
        pos[agent_index, source_step] - source_velocity * (0.1 * delta_step)
    )
    return valid, pos, heading, velocity


def build_context_fine_windows(
    *,
    pos: Tensor,
    heading: Tensor,
    valid: Tensor,
    shift: int = CONTINUOUS_AGENT_SHIFT,
    context_count: int = FLOW_CONTEXT_TOKEN_COUNT,
) -> dict[str, Tensor]:
    """Build fixed 10 Hz context windows independent of model configuration."""

    num_agents, num_raw_steps = valid.shape
    device = pos.device
    context_end_steps = torch.arange(shift, num_raw_steps, shift, device=device)[:context_count]
    if int(context_end_steps.numel()) != context_count:
        raise ValueError(
            f"Continuous-agent cache requires {context_count} context slots, "
            f"got {int(context_end_steps.numel())} from {num_raw_steps} raw steps."
        )

    context_start_steps = context_end_steps - shift
    point_offsets = torch.arange(1, shift + 1, device=device)
    point_steps = context_start_steps.unsqueeze(1) + point_offsets.unsqueeze(0)
    previous_steps = point_steps - 1

    fine_valid = valid[:, previous_steps].bool() & valid[:, point_steps].bool()
    fine_pos = pos[:, point_steps].contiguous().masked_fill(
        ~fine_valid.unsqueeze(-1), 0.0
    )
    fine_heading = heading[:, point_steps].contiguous().masked_fill(~fine_valid, 0.0)
    segment_valid = fine_valid.all(dim=-1)
    base_pos = pos[:, context_start_steps].contiguous().masked_fill(
        ~segment_valid.unsqueeze(-1), 0.0
    )
    base_heading = heading[:, context_start_steps].contiguous().masked_fill(
        ~segment_valid, 0.0
    )

    expected_shape = (num_agents, context_count, shift, 2)
    if tuple(fine_pos.shape) != expected_shape:
        raise ValueError(
            f"ctx_fine_pos has shape {tuple(fine_pos.shape)}, expected {expected_shape}."
        )
    return {
        "ctx_fine_base_pos": base_pos,
        "ctx_fine_base_heading": base_heading,
        "ctx_fine_pos": fine_pos,
        "ctx_fine_heading": fine_heading,
        "ctx_fine_valid": fine_valid.contiguous(),
    }


def build_continuous_agent_cache_fields(agent: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Create the configuration-independent agent context stored in SMART cache files."""

    valid = agent["valid_mask"].clone()
    pos = agent["position"][..., :2].clone().contiguous()
    heading = clean_heading_dense(valid, agent["heading"])
    velocity = agent["velocity"].clone()
    valid, pos, heading, _ = extrapolate_agent_to_previous_token_step(
        valid,
        pos,
        heading,
        velocity,
    )
    return build_context_fine_windows(pos=pos, heading=heading, valid=valid)


def cached_context_features(agent: Mapping[str, Any]) -> dict[str, Tensor]:
    """Read cached context and derive the lightweight model-facing views."""

    missing = [key for key in FLOW_CONTEXT_CACHE_KEYS if key not in agent]
    if missing:
        raise KeyError(
            "SMART cache is missing deterministic continuous-agent fields "
            f"{missing}; rebuild it with scripts/data/prepare_data.sh."
        )

    fine_base_pos = agent["ctx_fine_base_pos"]
    fine_base_heading = agent["ctx_fine_base_heading"]
    fine_pos = agent["ctx_fine_pos"]
    fine_heading = agent["ctx_fine_heading"]
    fine_valid = agent["ctx_fine_valid"].bool()
    context_valid = fine_valid.all(dim=-1).contiguous()
    sampled_pos = fine_pos[:, :, -1].contiguous().masked_fill(
        ~context_valid.unsqueeze(-1), 0.0
    )
    sampled_heading = fine_heading[:, :, -1].contiguous().masked_fill(
        ~context_valid, 0.0
    )
    return {
        "ctx_sampled_pos": sampled_pos,
        "ctx_sampled_heading": sampled_heading,
        "ctx_fine_base_pos": fine_base_pos,
        "ctx_fine_base_heading": fine_base_heading,
        "ctx_fine_pos": fine_pos,
        "ctx_fine_heading": fine_heading,
        "ctx_fine_valid": fine_valid,
        "ctx_valid": context_valid,
        "valid_mask": context_valid,
        "gt_pos": sampled_pos,
        "gt_heading": sampled_heading,
    }
