# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

import math

import torch
from torch import Tensor

_PI = math.pi


def _unit_x_like(vectors: Tensor) -> Tensor:
    axis = torch.zeros_like(vectors)
    axis[..., :1] = 1.0
    return axis


def _usable_direction(
    vectors: Tensor,
    substitute: Tensor,
    threshold: float,
) -> Tensor:
    xy = vectors[..., :2]
    squared_length = torch.sum(torch.pow(xy, 2), dim=-1, keepdim=True)
    return torch.where(squared_length > threshold, xy, substitute)


def angle_between_2d_vectors(ctr_vector: Tensor, nbr_vector: Tensor) -> Tensor:
    """Return the signed planar angle from each center vector to its neighbor."""

    center_xy = ctr_vector[..., :2]
    center = _usable_direction(
        center_xy,
        _unit_x_like(center_xy),
        1.0e-12,
    )
    neighbor = _usable_direction(nbr_vector, center, 1.0e-12)
    determinant = (
        center[..., 0].mul(neighbor[..., 1]).sub(center[..., 1].mul(neighbor[..., 0]))
    )
    inner_product = torch.sum(center.mul(neighbor), dim=-1)
    return torch.atan2(determinant, inner_product)


def safe_angle_from_2d_vector(vec: Tensor, eps: float = 1.0e-12) -> Tensor:
    """Angle of a 2D vector with zero-vector fallback to 0 radians."""

    xy = vec[..., :2]
    direction = _usable_direction(xy, _unit_x_like(xy), eps)
    return torch.atan2(direction[..., 1], direction[..., 0])


def safe_norm_2d(vec: Tensor, eps: float = 1.0e-12) -> Tensor:
    """Return an L2 norm whose derivative stays finite at the origin."""

    squared_length = torch.sum(torch.square(vec), dim=-1)
    return torch.sqrt(torch.add(squared_length, eps))


def wrap_angle(angle: Tensor, min_val: float = -_PI, max_val: float = _PI) -> Tensor:
    period = max_val - min_val
    return torch.remainder(torch.add(angle, max_val), period).add(min_val)
