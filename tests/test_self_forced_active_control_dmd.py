# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import pytest
import torch

from src.controls.kinematics import (
    CYCLIST_TYPE_ID,
    PEDESTRIAN_TYPE_ID,
    VEHICLE_TYPE_ID,
)
from src.models.self_forced_dmd_guidance import (
    active_control_dmd_surrogate_loss,
    build_active_control_mask,
    build_clean_dmd_direction,
)


def test_active_control_mask_keeps_lateral_only_for_pedestrians() -> None:
    agent_type = torch.tensor([VEHICLE_TYPE_ID, PEDESTRIAN_TYPE_ID, CYCLIST_TYPE_ID])

    mask = build_active_control_mask(
        agent_type=agent_type,
        flow_dim=3,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    expected = torch.tensor(
        [
            [[1.0, 0.0, 1.0]],
            [[1.0, 1.0, 1.0]],
            [[1.0, 0.0, 1.0]],
        ]
    )
    torch.testing.assert_close(mask, expected)


def test_active_control_dmd_stable_scale_filter_is_always_applied() -> None:
    committed = torch.ones((1, 2, 3))
    target_clean = torch.zeros_like(committed)
    generated_clean = -torch.ones_like(committed)
    active_mask = torch.ones((1, 1, 3))

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target_clean,
        generated_clean_norm=generated_clean,
        active_mask=active_mask,
        normalizer_eps=0.05,
    )
    torch.testing.assert_close(direction, torch.ones_like(direction))


def test_active_control_dmd_beta_tempers_teacher_score_direction_only() -> None:
    committed = torch.tensor([[[10.0, 0.0, 0.0]]])
    target_clean = torch.tensor([[[12.0, 0.0, 0.0]]])
    generated_clean = torch.tensor([[[9.0, 0.0, 0.0]]])

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target_clean,
        generated_clean_norm=generated_clean,
        active_mask=None,
        normalizer_eps=0.05,
        beta=0.5,
    )

    torch.testing.assert_close(direction, torch.tensor([[[3.0, 0.0, 0.0]]]))


def test_active_control_dmd_rejects_invalid_beta() -> None:
    committed = torch.zeros((1, 1, 3))
    target_clean = torch.zeros_like(committed)
    generated_clean = torch.zeros_like(committed)

    with pytest.raises(ValueError, match="beta"):
        build_clean_dmd_direction(
            committed_path_norm=committed,
            target_clean_norm=target_clean,
            generated_clean_norm=generated_clean,
            beta=0.0,
        )


def test_active_control_dmd_stable_scale_ignores_teacher_estimator_rms() -> None:
    committed = torch.zeros((1, 2, 3))
    target_clean = torch.zeros_like(committed)
    generated_clean = -torch.ones_like(committed)
    active_mask = torch.ones((1, 1, 3))

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target_clean,
        generated_clean_norm=generated_clean,
        active_mask=active_mask,
        normalizer_eps=0.05,
    )

    torch.testing.assert_close(direction, torch.full_like(direction, 20.0))


def test_active_control_dmd_stable_scale_uses_generator_teacher_abs_mean() -> None:
    committed = torch.tensor([[[2.0, 0.0, 0.0, 0.0]]])
    target_clean = torch.zeros_like(committed)
    generated_clean = -torch.ones_like(committed)
    active_mask = torch.ones((1, 1, 4))

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target_clean,
        generated_clean_norm=generated_clean,
        active_mask=active_mask,
        normalizer_eps=0.05,
    )

    torch.testing.assert_close(direction, torch.full_like(direction, 2.0))


def test_active_control_dmd_stable_scale_is_independent_per_agent() -> None:
    committed = torch.tensor(
        [
            [[2.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 0.0]],
            [[4.0, 0.0, 0.0, 0.0]],
        ]
    )
    target_clean = torch.zeros_like(committed)
    generated_clean = -torch.ones_like(committed)
    active_mask = torch.ones((3, 1, 4))

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target_clean,
        generated_clean_norm=generated_clean,
        active_mask=active_mask,
        normalizer_eps=0.05,
    )
    torch.testing.assert_close(
        direction,
        torch.tensor(
            [
                [[2.0, 2.0, 2.0, 2.0]],
                [[20.0, 20.0, 20.0, 20.0]],
                [[1.0, 1.0, 1.0, 1.0]],
            ]
        ),
    )


def test_active_control_dmd_loss_has_no_vehicle_lateral_gradient() -> None:
    committed = torch.zeros((2, 1, 3), requires_grad=True)
    dmd_direction = torch.ones_like(committed)
    active_mask = torch.tensor(
        [
            [[1.0, 0.0, 1.0]],
            [[1.0, 1.0, 1.0]],
        ]
    )

    loss, target = active_control_dmd_surrogate_loss(
        committed_path_norm=committed,
        dmd_direction=dmd_direction,
        active_mask=active_mask,
        dmd_injection_scale=0.25,
    )
    loss.backward()

    assert target.requires_grad is False
    torch.testing.assert_close(target, torch.full_like(target, 0.25))
    torch.testing.assert_close(committed.grad[0, 0, 1], torch.tensor(0.0))
    torch.testing.assert_close(
        committed.grad,
        torch.tensor(
            [
                [[-0.0625, 0.0, -0.0625]],
                [[-1.0 / 24.0, -1.0 / 24.0, -1.0 / 24.0]],
            ]
        ),
    )
