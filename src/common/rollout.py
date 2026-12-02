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

import torch


def _row_rotation(heading: torch.Tensor, *, to_global: bool) -> torch.Tensor:
    cosine = heading.cos()
    sine = heading.sin()
    matrix = torch.zeros((heading.shape[0], 2, 2), device=heading.device)
    matrix[:, 0, 0] = cosine
    matrix[:, 0, 1] = sine if to_global else -sine
    matrix[:, 1, 0] = -sine if to_global else sine
    matrix[:, 1, 1] = cosine
    return matrix


@torch.no_grad()
def _polygon_corners(
    pos: torch.Tensor,
    head: torch.Tensor,
    width_length: torch.Tensor,
) -> torch.Tensor:
    center_x, center_y = pos.unbind(dim=-1)
    width, length = width_length.unbind(dim=-1)
    half_cosine = head.cos().mul(0.5)
    half_sine = head.sin().mul(0.5)
    longitudinal_x = length.mul(half_cosine)
    longitudinal_y = length.mul(half_sine)
    lateral_x = width.mul(half_sine)
    lateral_y = width.mul(half_cosine)

    front_x = center_x.add(longitudinal_x)
    front_y = center_y.add(longitudinal_y)
    back_x = center_x.sub(longitudinal_x)
    back_y = center_y.sub(longitudinal_y)
    corners = (
        torch.stack((front_x.sub(lateral_x), front_y.add(lateral_y)), dim=-1),
        torch.stack((front_x.add(lateral_x), front_y.sub(lateral_y)), dim=-1),
        torch.stack((back_x.add(lateral_x), back_y.sub(lateral_y)), dim=-1),
        torch.stack((back_x.sub(lateral_x), back_y.add(lateral_y)), dim=-1),
    )
    return torch.stack(corners, dim=-2)


def cal_polygon_contour(
    pos: torch.Tensor,
    head: torch.Tensor,
    width_length: torch.Tensor,
) -> torch.Tensor:
    """Return four ordered corners for each oriented vehicle box."""

    return _polygon_corners(pos, head, width_length)


def transform_to_global(
    pos_local: torch.Tensor,
    head_local: torch.Tensor | None,
    pos_now: torch.Tensor,
    head_now: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Move row-vector positions and optional headings into world coordinates."""

    rotation = _row_rotation(head_now, to_global=True)
    pos_global = torch.bmm(pos_local, rotation).add(pos_now.unsqueeze(1))
    if head_local is None:
        return pos_global, None
    return pos_global, head_local.add(head_now.unsqueeze(1))


def transform_to_local(
    pos_global: torch.Tensor,
    head_global: torch.Tensor | None,
    pos_now: torch.Tensor,
    head_now: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Move row-vector positions and optional headings into an ego frame."""

    centered = pos_global.sub(pos_now.unsqueeze(1))
    pos_local = torch.bmm(centered, _row_rotation(head_now, to_global=False))
    if head_global is None:
        return pos_local, None
    return pos_local, head_global.sub(head_now.unsqueeze(1))
