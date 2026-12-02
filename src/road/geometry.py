# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import torch
from torch import Tensor


def wrap_angle(angle: Tensor) -> Tensor:
    """Wrap angles into a stable range.

    Args:
        angle: Angle tensor of arbitrary shape.

    Returns:
        Tensor: Same shape as the input, with values wrapped to ``[-pi, pi]``.
    """
    return torch.atan2(angle.sin(), angle.cos())


def _reshape_agent_shape(shape_lwh: Tensor, target_dim: int) -> tuple[Tensor, Tensor]:
    """Expand agent sizes to match the candidate trajectory shape.

    Args:
        shape_lwh: Per-agent ``[length, width, height]`` tensor of shape
            ``[n_agent, 3]``.
        target_dim: Number of dimensions of the center-point tensor.

    Returns:
        tuple[Tensor, Tensor]: Length and width tensors, shaped ``[1, n_agent, 1]``
        or ``[n_agent, 1]`` so they broadcast directly against the center tensor.
    """
    if shape_lwh.dim() != 2 or shape_lwh.shape[-1] < 2:
        raise ValueError(
            "shape_lwh must have shape [n_agent, >=2], "
            f"got {tuple(shape_lwh.shape)}."
        )
    length = shape_lwh[:, 0]
    width = shape_lwh[:, 1]
    if target_dim == 4:
        return length.view(1, -1, 1), width.view(1, -1, 1)
    if target_dim == 3:
        return length.view(-1, 1), width.view(-1, 1)
    raise ValueError(f"center_xy must be [K,N,T,2] or [N,T,2], got dim={target_dim}.")


def build_box_corners(center_xy: Tensor, heading: Tensor, shape_lwh: Tensor) -> Tensor:
    """Build the four box corners from center, heading, and size.

    Args:
        center_xy: Agent center points of shape ``[n_candidate, n_agent, n_step, 2]``
            or ``[n_agent, n_step, 2]``.
        heading: Agent headings, same shape as ``center_xy`` without the last
            coordinate axis.
        shape_lwh: Agent sizes of shape ``[n_agent, 3]``; the first two values are
            length and width.

    Returns:
        Tensor: Box corners of shape ``center_xy.shape[:-1] + [4, 2]``.
    """
    if center_xy.shape[:-1] != heading.shape:
        raise ValueError(
            "center_xy and heading shapes do not match: "
            f"center_xy={tuple(center_xy.shape)}, heading={tuple(heading.shape)}."
        )
    if center_xy.shape[-1] != 2:
        raise ValueError(f"center_xy last dim must be 2, got {center_xy.shape[-1]}.")

    length, width = _reshape_agent_shape(shape_lwh.to(center_xy.device), center_xy.dim())
    half_l = length.to(center_xy.dtype) * 0.5
    half_w = width.to(center_xy.dtype) * 0.5

    local_x = torch.stack([half_l, half_l, -half_l, -half_l], dim=-1)
    local_y = torch.stack([half_w, -half_w, -half_w, half_w], dim=-1)

    cos_h = heading.cos().unsqueeze(-1)
    sin_h = heading.sin().unsqueeze(-1)
    corner_x = local_x * cos_h - local_y * sin_h
    corner_y = local_x * sin_h + local_y * cos_h
    corners = torch.stack([corner_x, corner_y], dim=-1)
    return center_xy.unsqueeze(-2) + corners


def corner_distance_score(
    pred_xy: Tensor,
    pred_heading: Tensor,
    gt_xy: Tensor,
    gt_heading: Tensor,
    shape_lwh: Tensor,
    valid_mask: Tensor,
) -> Tensor:
    """Compute the mean box-corner distance used for RoaD candidate selection.

    Args:
        pred_xy: Candidate center points of shape ``[n_candidate, n_agent, n_step, 2]``.
        pred_heading: Candidate headings of shape ``[n_candidate, n_agent, n_step]``.
        gt_xy: GT center points of shape ``[n_agent, n_step, 2]``.
        gt_heading: GT headings of shape ``[n_agent, n_step]``.
        shape_lwh: Agent sizes of shape ``[n_agent, 3]``.
        valid_mask: GT validity mask for steps included in the score, shape ``[n_agent, n_step]``.

    Returns:
        Tensor: Mean distance per candidate and agent, shape ``[n_candidate, n_agent]``.
    """
    if pred_xy.dim() != 4:
        raise ValueError(f"pred_xy must have shape [K,N,T,2], got {tuple(pred_xy.shape)}.")
    if gt_xy.dim() != 3:
        raise ValueError(f"gt_xy must have shape [N,T,2], got {tuple(gt_xy.shape)}.")
    if pred_xy.shape[1:3] != gt_xy.shape[:2]:
        raise ValueError(
            "Candidate and GT horizon shapes do not match: "
            f"pred={tuple(pred_xy.shape)}, gt={tuple(gt_xy.shape)}."
        )

    pred_corners = build_box_corners(pred_xy, pred_heading, shape_lwh)
    gt_corners = build_box_corners(gt_xy, gt_heading, shape_lwh).unsqueeze(0)
    corner_dist = torch.linalg.norm(pred_corners - gt_corners, dim=-1).mean(dim=-1)

    mask = valid_mask.to(device=pred_xy.device, dtype=torch.bool).unsqueeze(0)
    masked_dist = corner_dist.masked_fill(~mask, 0.0)
    denom = mask.sum(dim=-1).clamp_min(1).to(dtype=pred_xy.dtype)
    score = masked_dist.sum(dim=-1) / denom
    no_valid = mask.sum(dim=-1) == 0
    return score.masked_fill(no_valid, torch.inf)
