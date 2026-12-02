# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

import math

import torch

from src.common.geometry import (
    angle_between_2d_vectors,
    safe_angle_from_2d_vector,
    safe_norm_2d,
    wrap_angle,
)
from src.common.rollout import (
    cal_polygon_contour,
    transform_to_global,
    transform_to_local,
)


def test_planar_geometry_handles_zero_vectors_with_finite_gradients() -> None:
    center = torch.tensor([[0.0, 0.0], [1.0, 0.0]], requires_grad=True)
    neighbor = torch.tensor([[0.0, 0.0], [0.0, 1.0]], requires_grad=True)

    result = (
        angle_between_2d_vectors(center, neighbor)
        + safe_angle_from_2d_vector(neighbor)
        + safe_norm_2d(neighbor)
    )
    result.sum().backward()

    assert torch.isfinite(result).all()
    assert torch.isfinite(center.grad).all()
    assert torch.isfinite(neighbor.grad).all()
    torch.testing.assert_close(result[0], torch.tensor(1.0e-6))


def test_signed_angles_and_wrapping_follow_public_math_definitions() -> None:
    center = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    neighbor = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    torch.testing.assert_close(
        angle_between_2d_vectors(center, neighbor),
        torch.tensor([math.pi / 2.0, -math.pi / 2.0]),
    )
    torch.testing.assert_close(
        wrap_angle(torch.tensor([-math.pi, math.pi, 3.0 * math.pi])),
        torch.tensor([-math.pi, -math.pi, -math.pi]),
    )


def test_polygon_corner_order_matches_vehicle_axes() -> None:
    position = torch.tensor([[[[3.0, -2.0]]]])
    heading = torch.zeros((1, 1, 1))
    width_length = torch.tensor([[[[2.0, 4.0]]]])

    corners = cal_polygon_contour(position, heading, width_length)

    expected = torch.tensor([[[[[5.0, -1.0], [5.0, -3.0], [1.0, -3.0], [1.0, -1.0]]]]])
    torch.testing.assert_close(corners, expected)
    assert not corners.requires_grad


def test_local_and_global_coordinate_transforms_are_inverse() -> None:
    local_position = torch.tensor(
        [[[1.0, 0.0], [0.0, 2.0]], [[-1.0, 3.0], [2.0, 1.0]]],
        requires_grad=True,
    )
    local_heading = torch.tensor([[0.1, -0.2], [0.3, 0.4]], requires_grad=True)
    origin = torch.tensor([[4.0, -3.0], [1.0, 2.0]], requires_grad=True)
    origin_heading = torch.tensor([0.5, -0.7], requires_grad=True)

    global_position, global_heading = transform_to_global(
        local_position,
        local_heading,
        origin,
        origin_heading,
    )
    recovered_position, recovered_heading = transform_to_local(
        global_position,
        global_heading,
        origin,
        origin_heading,
    )

    torch.testing.assert_close(recovered_position, local_position)
    torch.testing.assert_close(recovered_heading, local_heading)
    (global_position.sum() + global_heading.sum()).backward()
    for value in (local_position, local_heading, origin, origin_heading):
        assert torch.isfinite(value.grad).all()


def test_coordinate_transform_preserves_optional_heading_and_dtype() -> None:
    position = torch.zeros((2, 3, 2), dtype=torch.float32)
    origin = torch.ones((2, 2), dtype=torch.float32)
    heading = torch.zeros(2, dtype=torch.float32)

    transformed, transformed_heading = transform_to_global(
        position,
        None,
        origin,
        heading,
    )

    assert transformed.dtype == torch.float32
    assert transformed_heading is None
    torch.testing.assert_close(transformed, origin.unsqueeze(1).expand_as(position))
