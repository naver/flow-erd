# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor

from src.controls.kinematics import (
    CONTROL_FLOW_DIM,
    POSE_FLOW_DIM,
    POSE_NORM_POS_SCALE_M,
    build_rolling_control_target,
)
from src.common.rollout import transform_to_local


def masked_mean_square_loss(
    pred: Tensor,
    target: Tensor,
    mask: Tensor | None = None,
    eps: float = 1.0e-6,
) -> Tensor:
    """Compute a mask-aware mean squared error.

    Args:
        pred: Prediction tensor. Shape is typically ``[n, T, C]``.
        target: Target tensor with the same shape as the prediction.
        mask: Optional validity mask. ``None`` uses all values.
            Its shape must be broadcastable to ``pred``.
        eps: Small value preventing a zero denominator.

    Returns:
        Tensor: Scalar mean squared error. Shape is ``[]``.
    """
    diff_square = (pred - target).square()
    if mask is None:
        return diff_square.mean()

    weight = mask.to(device=pred.device, dtype=pred.dtype)
    while weight.dim() < diff_square.dim():
        weight = weight.unsqueeze(-1)
    return (diff_square * weight).sum() / weight.expand_as(diff_square).sum().clamp_min(eps)


def get_anchor0_valid_mask(agent_features: Dict[str, Tensor]) -> Tensor:
    """Select the valid agents of the first flow anchor starting from the initial 1 s context.

    Args:
        agent_features: Agent-feature dict produced by ``FlowTokenProcessor``.
            In eval mode it contains ``flow_eval_mask`` and the state used for
            the closed-loop rollout.

    Returns:
        Tensor: Mask indicating whether the first anchor is used for
            self-forced training. Shape is ``[n_agent]``.
    """
    if "flow_eval_mask" in agent_features:
        flow_eval_mask = agent_features["flow_eval_mask"]
        if flow_eval_mask.dim() != 2 or flow_eval_mask.shape[1] == 0:
            raise ValueError(
                "flow_eval_mask must have shape [n_agent, n_anchor] with at least one anchor."
            )
        return flow_eval_mask[:, 0].bool()

    if "valid_mask" not in agent_features:
        raise KeyError("agent_features must contain either flow_eval_mask or valid_mask.")
    valid_mask = agent_features["valid_mask"]
    if valid_mask.dim() != 2 or valid_mask.shape[1] == 0:
        raise ValueError("valid_mask must have shape [n_agent, n_step].")
    return valid_mask[:, -1].bool()


def build_anchor_normalized_committed_path(
    pred_traj_10hz: Tensor,
    pred_head_10hz: Tensor,
    current_pos: Tensor,
    current_head: Tensor,
    flow_window_steps: int,
    pos_scale_m: float = 20.0,
) -> Tensor:
    """Convert the committed N-second rollout to a normalized path in the given anchor's frame.

    Args:
        pred_traj_10hz: Center points actually executed closed-loop.
            Shape is ``[n_row, T_rollout, 2]``. For multi-anchor replicated
            rollouts, rows are the anchor-major flattened ``n_selected * n_agent``.
        pred_head_10hz: Headings of the same rollout. Shape is ``[n_row, T_rollout]``.
        current_pos: Anchor-origin center point of each row. Shape is ``[n_row, 2]``.
        current_head: Anchor-origin heading of each row. Shape is ``[n_row]``.
        flow_window_steps: Pretrain flow window length, in 10 Hz steps.
        pos_scale_m: Meter scale used to normalize positions in flow training.

    Returns:
        Tensor: Normalized committed rollout in the anchor frame.
            Shape is ``[n_row, flow_window_steps, 4]`` with last dimension
            ``[x/scale, y/scale, cos(local_heading), sin(local_heading)]``.
    """
    if pred_traj_10hz.dim() != 3 or pred_traj_10hz.shape[-1] != 2:
        raise ValueError("pred_traj_10hz must have shape [n_row, T, 2].")
    if pred_head_10hz.shape[:2] != pred_traj_10hz.shape[:2]:
        raise ValueError("pred_head_10hz must have shape [n_row, T] matching pred_traj_10hz.")
    if pred_traj_10hz.shape[1] < flow_window_steps:
        raise ValueError(
            "Committed rollout is shorter than flow_window_steps: "
            f"got {pred_traj_10hz.shape[1]} and {flow_window_steps}."
        )
    if tuple(current_pos.shape) != (pred_traj_10hz.shape[0], 2):
        raise ValueError(
            "current_pos must have shape [n_row, 2] matching pred_traj_10hz rows, "
            f"got {tuple(current_pos.shape)}."
        )
    if tuple(current_head.shape) != (pred_traj_10hz.shape[0],):
        raise ValueError(
            "current_head must have shape [n_row] matching pred_traj_10hz rows, "
            f"got {tuple(current_head.shape)}."
        )

    # path_pos/head shape: [n_row, flow_window_steps, 2] / [n_row, flow_window_steps]
    path_pos = pred_traj_10hz[:, :flow_window_steps]
    path_head = pred_head_10hz[:, :flow_window_steps]

    path_pos_local, path_head_local = transform_to_local(
        pos_global=path_pos,
        head_global=path_head,
        pos_now=current_pos,
        head_now=current_head,
    )
    return torch.stack(
        [
            path_pos_local[..., 0] / float(pos_scale_m),
            path_pos_local[..., 1] / float(pos_scale_m),
            path_head_local.cos(),
            path_head_local.sin(),
        ],
        dim=-1,
    )


def build_anchor0_normalized_committed_path(
    pred_traj_10hz: Tensor,
    pred_head_10hz: Tensor,
    agent_features: Dict[str, Tensor],
    flow_window_steps: int,
    pos_scale_m: float = 20.0,
) -> Tensor:
    """Convert the actually committed N-second rollout to a normalized path in the first anchor's frame.

    Args:
        pred_traj_10hz: Center points actually executed closed-loop.
            Shape is ``[n_agent, T_rollout, 2]``.
        pred_head_10hz: Headings of the same rollout. Shape is ``[n_agent, T_rollout]``.
        agent_features: Eval-mode agent-feature dict. Must contain ``ctx_sampled_pos``
            and ``ctx_sampled_heading``.
        flow_window_steps: Pretrain flow window length, in 10 Hz steps.
        pos_scale_m: Meter scale used to normalize positions in flow training.

    Returns:
        Tensor: Normalized committed rollout in the first anchor's frame.
            Shape is ``[n_agent, flow_window_steps, 4]`` with last dimension
            ``[x/scale, y/scale, cos(local_heading), sin(local_heading)]``.
    """
    if "ctx_sampled_pos" not in agent_features or "ctx_sampled_heading" not in agent_features:
        raise KeyError("agent_features must contain ctx_sampled_pos and ctx_sampled_heading.")

    # Anchor 0 refers to the last 1 s point of the history (raw step 10), so ctx slot 1 is the origin.
    return build_anchor_normalized_committed_path(
        pred_traj_10hz=pred_traj_10hz,
        pred_head_10hz=pred_head_10hz,
        current_pos=agent_features["ctx_sampled_pos"][:, 1],
        current_head=agent_features["ctx_sampled_heading"][:, 1],
        flow_window_steps=flow_window_steps,
        pos_scale_m=pos_scale_m,
    )


def build_anchor0_normalized_committed_control(
    committed_path_norm: Tensor,
    agent_features: Dict[str, Tensor],
    anchor_mask: Tensor,
    *,
    pos_scale_m: float,
    vehicle_yaw_scale_rad: float,
    pedestrian_yaw_scale_rad: float,
    cyclist_yaw_scale_rad: float,
    vehicle_no_slip_point_ratio: float = 0.0,
    cyclist_no_slip_point_ratio: float = 0.0,
    pose_pos_scale_m: float = POSE_NORM_POS_SCALE_M,
) -> Tensor:
    """Convert the first-anchor pose rollout to a control-space self-forced flow state.

    Args:
        committed_path_norm: Anchor-local pose path produced by
            ``build_anchor0_normalized_committed_path``.
            Shape is ``[n_valid_agent, T, 4]``.
        agent_features: Eval-mode agent-feature dict. Must contain ``type``.
        anchor_mask: Agent mask used at the first anchor. Shape is ``[n_agent]``.
        pos_scale_m: Normalization scale for control displacement.
        vehicle_yaw_scale_rad: Vehicle yaw normalization scale.
        pedestrian_yaw_scale_rad: Pedestrian yaw normalization scale.
        cyclist_yaw_scale_rad: Cyclist yaw normalization scale.
        vehicle_no_slip_point_ratio: No-slip point offset ratio multiplied by the vehicle box length.
        cyclist_no_slip_point_ratio: No-slip point offset ratio multiplied by the cyclist box length.
        pose_pos_scale_m: Pose-space position normalization scale.

    Returns:
        Tensor: Normalized rolling control path.
            Shape is ``[n_valid_agent, T, 3]``.
    """
    if committed_path_norm.ndim != 3 or committed_path_norm.shape[-1] != POSE_FLOW_DIM:
        raise ValueError(
            "committed_path_norm must have shape [n_valid_agent, T, 4], "
            f"got {tuple(committed_path_norm.shape)}."
        )
    if "type" not in agent_features:
        raise KeyError("agent_features must contain type for control-space self-forced loss.")
    if (
        (vehicle_no_slip_point_ratio > 0.0 or cyclist_no_slip_point_ratio > 0.0)
        and "shape" not in agent_features
    ):
        raise KeyError(
            "agent_features must contain shape when vehicle/cyclist no-slip point ratio > 0 "
            "for control-space self-forced loss."
        )
    if anchor_mask.ndim != 1:
        raise ValueError(f"anchor_mask must have shape [n_agent], got {tuple(anchor_mask.shape)}.")

    agent_type = agent_features["type"][anchor_mask].to(device=committed_path_norm.device)
    agent_length = (
        agent_features["shape"][anchor_mask, 0].to(device=committed_path_norm.device)
        if "shape" in agent_features
        else None
    )
    return build_packed_normalized_committed_control(
        committed_path_norm=committed_path_norm,
        agent_type=agent_type,
        agent_length=agent_length,
        pos_scale_m=pos_scale_m,
        vehicle_yaw_scale_rad=vehicle_yaw_scale_rad,
        pedestrian_yaw_scale_rad=pedestrian_yaw_scale_rad,
        cyclist_yaw_scale_rad=cyclist_yaw_scale_rad,
        vehicle_no_slip_point_ratio=vehicle_no_slip_point_ratio,
        cyclist_no_slip_point_ratio=cyclist_no_slip_point_ratio,
        pose_pos_scale_m=pose_pos_scale_m,
    )


def build_packed_normalized_committed_control(
    committed_path_norm: Tensor,
    agent_type: Tensor,
    agent_length: Tensor | None,
    *,
    pos_scale_m: float,
    vehicle_yaw_scale_rad: float,
    pedestrian_yaw_scale_rad: float,
    cyclist_yaw_scale_rad: float,
    vehicle_no_slip_point_ratio: float = 0.0,
    cyclist_no_slip_point_ratio: float = 0.0,
    pose_pos_scale_m: float = POSE_NORM_POS_SCALE_M,
) -> Tensor:
    """Convert a packed anchor-local pose rollout to a control-space flow state.

    Core of ``build_anchor0_normalized_committed_control``. It takes agent
    attributes directly as packed tensors so it also works on rows packed per
    (agent, anchor), as in multi-anchor training.

    Args:
        committed_path_norm: Anchor-local pose path.
            Shape is ``[n_row, T, 4]``.
        agent_type: Agent type of each row. Shape is ``[n_row]``.
        agent_length: Agent box length of each row. Shape is ``[n_row]``;
            may be ``None`` when the no-slip point ratios are unused.
        pos_scale_m: Normalization scale for control displacement.
        vehicle_yaw_scale_rad: Vehicle yaw normalization scale.
        pedestrian_yaw_scale_rad: Pedestrian yaw normalization scale.
        cyclist_yaw_scale_rad: Cyclist yaw normalization scale.
        vehicle_no_slip_point_ratio: No-slip point offset ratio multiplied by the vehicle box length.
        cyclist_no_slip_point_ratio: No-slip point offset ratio multiplied by the cyclist box length.
        pose_pos_scale_m: Pose-space position normalization scale.

    Returns:
        Tensor: Normalized rolling control path. Shape is ``[n_row, T, 3]``.
    """
    if committed_path_norm.ndim != 3 or committed_path_norm.shape[-1] != POSE_FLOW_DIM:
        raise ValueError(
            "committed_path_norm must have shape [n_row, T, 4], "
            f"got {tuple(committed_path_norm.shape)}."
        )
    if agent_type.shape[0] != committed_path_norm.shape[0]:
        raise ValueError(
            "agent_type row count must match committed_path_norm batch: "
            f"got {agent_type.shape[0]} and {committed_path_norm.shape[0]}."
        )
    if committed_path_norm.shape[0] == 0:
        return committed_path_norm.new_zeros((0, committed_path_norm.shape[1], CONTROL_FLOW_DIM))

    future_pos = committed_path_norm[..., :2] * float(pose_pos_scale_m)
    future_head = torch.atan2(committed_path_norm[..., 3], committed_path_norm[..., 2])
    current_pos = future_pos.new_zeros((future_pos.shape[0], 2))
    current_head = future_head.new_zeros((future_head.shape[0],))
    return build_rolling_control_target(
        future_pos=future_pos,
        future_head=future_head,
        current_pos=current_pos,
        current_head=current_head,
        agent_type=agent_type,
        agent_length=agent_length,
        pos_scale_m=pos_scale_m,
        vehicle_yaw_scale_rad=vehicle_yaw_scale_rad,
        pedestrian_yaw_scale_rad=pedestrian_yaw_scale_rad,
        cyclist_yaw_scale_rad=cyclist_yaw_scale_rad,
        vehicle_no_slip_point_ratio=vehicle_no_slip_point_ratio,
        cyclist_no_slip_point_ratio=cyclist_no_slip_point_ratio,
    )
