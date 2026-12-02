# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# Derived from CAT-K (https://github.com/NVlabs/catk),
# NVIDIA Source Code License for CAT-K (licenses/NVIDIA_CATK_LICENSE):
# research or evaluation purposes only.
# Original CAT-K notice:
# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Checks for extending an agent's first observations back to a token boundary.

The expected tensors below are written out from the rule the cache documents,
not copied from any earlier implementation. An agent whose first valid step is
not on a ``shift``-step boundary is extended back to the previous boundary. An
agent first seen exactly at the current step (index 10) whose boundary step
before it is unobserved is extended one full token, so its history is never
empty. Filled steps copy heading and velocity from the first valid step, and
each filled position walks back from it by velocity * 0.1 s per step.
"""

import torch

from src.data.continuous_agent_cache import (
    extrapolate_agent_to_previous_token_step,
)

CURRENT_STEP = 10
STEP_SECONDS = 0.1


def _steps_to_fill(first_step: int, boundary_observed: bool, shift: int) -> int:
    if first_step == CURRENT_STEP and not boundary_observed:
        return shift
    return first_step - (first_step // shift) * shift


def _expected_after_fill(
    *,
    shift: int,
    valid: torch.Tensor,
    pos: torch.Tensor,
    heading: torch.Tensor,
    vel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    valid, pos, heading, vel = (x.clone() for x in (valid, pos, heading, vel))
    boundary = CURRENT_STEP - shift
    for agent in range(valid.shape[0]):
        observed = valid[agent].nonzero().flatten()
        if observed.numel() == 0:
            continue
        first = int(observed[0])
        boundary_observed = 0 <= boundary < valid.shape[1] and bool(valid[agent, boundary])
        count = _steps_to_fill(first, boundary_observed, shift)
        if count == 0:
            continue
        filled = torch.arange(first - count, first)
        back_by = (first - filled).to(pos.dtype).unsqueeze(-1)
        first_heading = heading[agent, first].clone()
        first_vel = vel[agent, first].clone()
        first_pos = pos[agent, first].clone()
        valid[agent, filled] = True
        heading[agent, filled] = first_heading
        vel[agent, filled] = first_vel
        pos[agent, filled] = first_pos - first_vel * (STEP_SECONDS * back_by)
    return valid, pos, heading, vel


def test_fill_walks_position_back_from_first_observation() -> None:
    valid = torch.zeros((1, 12), dtype=torch.bool)
    valid[0, 7:] = True
    pos = torch.zeros((1, 12, 2))
    pos[0, 7] = torch.tensor([10.0, 20.0])
    heading = torch.zeros((1, 12))
    heading[0, 7] = 0.5
    vel = torch.zeros((1, 12, 2))
    vel[0, 7] = torch.tensor([2.0, -1.0])

    out_valid, out_pos, out_heading, out_vel = extrapolate_agent_to_previous_token_step(
        valid=valid, pos=pos, heading=heading, velocity=vel, shift=5
    )

    assert out_valid[0].tolist() == [False] * 5 + [True] * 7
    torch.testing.assert_close(out_pos[0, 5], torch.tensor([9.6, 20.2]))
    torch.testing.assert_close(out_pos[0, 6], torch.tensor([9.8, 20.1]))
    assert out_heading[0, 5:7].tolist() == [0.5, 0.5]
    torch.testing.assert_close(out_vel[0, 5:7], vel[0, 7].expand(2, 2))


def test_fill_matches_rule_on_mixed_first_steps() -> None:
    generator = torch.Generator().manual_seed(20260521)
    n_agent, n_step, shift = 9, 18, 5
    valid = torch.zeros((n_agent, n_step), dtype=torch.bool)
    # First observed step per agent; the ninth agent is never observed.
    for agent, first in enumerate([0, 1, 4, 5, 7, 10, 10, 13]):
        valid[agent, first:] = True
    # First seen at the current step, but the boundary before it is observed.
    valid[6, 5] = True

    pos = torch.randn((n_agent, n_step, 2), generator=generator)
    heading = torch.randn((n_agent, n_step), generator=generator)
    vel = torch.randn((n_agent, n_step, 2), generator=generator)

    actual = extrapolate_agent_to_previous_token_step(
        valid=valid.clone(),
        pos=pos.clone(),
        heading=heading.clone(),
        velocity=vel.clone(),
        shift=shift,
    )
    expected = _expected_after_fill(
        shift=shift, valid=valid, pos=pos, heading=heading, vel=vel
    )

    torch.testing.assert_close(actual[0], expected[0], atol=0.0, rtol=0.0)
    for got, want in zip(actual[1:], expected[1:]):
        torch.testing.assert_close(got, want, atol=1.0e-6, rtol=1.0e-6)


def test_fill_is_noop_when_first_steps_sit_on_boundaries() -> None:
    generator = torch.Generator().manual_seed(20260522)
    valid = torch.zeros((4, 16), dtype=torch.bool)
    valid[0, 0:] = True
    valid[1, 5:] = True
    valid[2, 10:] = True
    valid[2, 5] = True

    pos = torch.randn((4, 16, 2), generator=generator)
    heading = torch.randn((4, 16), generator=generator)
    vel = torch.randn((4, 16, 2), generator=generator)

    actual = extrapolate_agent_to_previous_token_step(
        valid=valid.clone(),
        pos=pos.clone(),
        heading=heading.clone(),
        velocity=vel.clone(),
        shift=5,
    )

    for got, unchanged in zip(actual, (valid, pos, heading, vel)):
        torch.testing.assert_close(got, unchanged, atol=0.0, rtol=0.0)
