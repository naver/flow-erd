# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


POSE_FLOW_DIM = 4
CONTROL_FLOW_DIM = 3
DEFAULT_CONTROL_POS_SCALE_M = 1.0
DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD = 0.025
DEFAULT_CONTROL_ROUND_TRIP_MAX_POSITION_ERROR_M = 0.5
DEFAULT_CONTROL_VEHICLE_NO_SLIP_POINT_RATIO = 0.0
DEFAULT_CONTROL_CYCLIST_NO_SLIP_POINT_RATIO = 0.0
POSE_NORM_POS_SCALE_M = 20.0

# Integer mapping shared by the repo's agent encoder and dataset preprocessing.
# The default control-space codes the "only pedestrian is holonomic, everything else is
# non-holonomic" branch directly on top of this convention, so if a caller passes a different
# indexing, training proceeds silently even with the wrong decoder applied.
# Intentionally exposed so that if the mapping shifts, these constants and
# _validate_agent_type() are fixed together in one place.
VEHICLE_TYPE_ID = 0
PEDESTRIAN_TYPE_ID = 1
CYCLIST_TYPE_ID = 2
_VALID_AGENT_TYPE_IDS = (VEHICLE_TYPE_ID, PEDESTRIAN_TYPE_ID, CYCLIST_TYPE_ID)
_CONTROL_NO_SLIP_CONFIG_KEYS = (
    "control_vehicle_no_slip_point_ratio",
    "control_cyclist_no_slip_point_ratio",
)


def build_control_consumer_config(config: Any, model_config: Any) -> dict[str, Any]:
    """Inject the model-level no-slip ratios into a control-space consumer."""
    resolved_config = dict(config)
    for key in _CONTROL_NO_SLIP_CONFIG_KEYS:
        resolved_config[key] = float(getattr(model_config, key))
    return resolved_config


def _validate_agent_type(agent_type: Tensor) -> None:
    """Check that agent_type values fall within the integer mapping this module assumes.

    Args:
        agent_type: Agent type tensor to check. Arbitrary shape.
    """
    if agent_type.numel() == 0:
        return
    type_min = int(agent_type.min().item())
    type_max = int(agent_type.max().item())
    if type_min < 0 or type_max > CYCLIST_TYPE_ID:
        raise ValueError(
            "agent_type must follow the repo convention "
            f"{{VEHICLE={VEHICLE_TYPE_ID}, PEDESTRIAN={PEDESTRIAN_TYPE_ID}, "
            f"CYCLIST={CYCLIST_TYPE_ID}}}; got values in [{type_min}, {type_max}]."
        )


def _validate_control_agent_type(control: Tensor, agent_type: Tensor) -> None:
    """Check that the control batch and agent type batch match each other.

    Args:
        control: Control to normalize or denormalize. Shape ``[N, ..., 3]``.
        agent_type: Agent types. Shape ``[N]``.

    Raises:
        ValueError: If the batch size or agent type values are invalid.
    """
    if agent_type.ndim != 1 or agent_type.shape[0] != control.shape[0]:
        raise ValueError(
            "agent_type must have shape [N] and match control batch, "
            f"got {tuple(agent_type.shape)} and {tuple(control.shape)}."
        )
    _validate_agent_type(agent_type)


def validate_control_yaw_scale_config(
    *,
    vehicle_yaw_scale_rad: float | None,
    pedestrian_yaw_scale_rad: float | None,
    cyclist_yaw_scale_rad: float | None,
) -> tuple[float, float, float]:
    """Validate the per-agent yaw normalization scales from the config."""
    scales = {
        "control_vehicle_yaw_scale_rad": vehicle_yaw_scale_rad,
        "control_pedestrian_yaw_scale_rad": pedestrian_yaw_scale_rad,
        "control_cyclist_yaw_scale_rad": cyclist_yaw_scale_rad,
    }
    validated = []
    for name, value in scales.items():
        if value is None:
            raise ValueError(f"{name} must be configured for control-space flow.")
        scale = float(value)
        if scale <= 0.0:
            raise ValueError(f"{name} must be positive, got {scale}.")
        validated.append(scale)
    return validated[0], validated[1], validated[2]


def validate_control_no_slip_ratio_config(
    *,
    vehicle_no_slip_point_ratio: float | None,
    cyclist_no_slip_point_ratio: float | None,
) -> tuple[float, float]:
    """Validate the vehicle/cyclist no-slip point offset ratios."""
    ratios = {
        "control_vehicle_no_slip_point_ratio": vehicle_no_slip_point_ratio,
        "control_cyclist_no_slip_point_ratio": cyclist_no_slip_point_ratio,
    }
    validated = []
    for name, value in ratios.items():
        if value is None:
            raise ValueError(f"{name} must be configured for control-space flow.")
        ratio = float(value)
        if ratio < 0.0:
            raise ValueError(f"{name} must be non-negative, got {ratio}.")
        validated.append(ratio)
    return validated[0], validated[1]


def resolve_control_yaw_scale(
    agent_type: Tensor,
    vehicle_yaw_scale_rad: float,
    pedestrian_yaw_scale_rad: float,
    cyclist_yaw_scale_rad: float,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> Tensor:
    """Select the yaw normalization scale for each agent type.

    Args:
        agent_type: Agent types. Shape ``[N]``.
            Vehicle is ``0``, pedestrian is ``1``, cyclist is ``2``.
        vehicle_yaw_scale_rad: Vehicle yaw normalization scale.
        pedestrian_yaw_scale_rad: Pedestrian yaw normalization scale.
        cyclist_yaw_scale_rad: Cyclist yaw normalization scale.
        dtype: Dtype of the returned tensor. Defaults to ``torch.float32``.
        device: Device of the returned tensor. Defaults to the ``agent_type`` device.

    Returns:
        Tensor: Per-agent yaw scales. Shape ``[N]``.
    """
    if agent_type.ndim != 1:
        raise ValueError(f"agent_type must have shape [N], got {tuple(agent_type.shape)}.")
    if device is None:
        device = agent_type.device
    if dtype is None:
        dtype = torch.float32

    agent_type_device = agent_type.to(device=device)
    _validate_agent_type(agent_type_device)
    vehicle_scale, pedestrian_scale, cyclist_scale = validate_control_yaw_scale_config(
        vehicle_yaw_scale_rad=vehicle_yaw_scale_rad,
        pedestrian_yaw_scale_rad=pedestrian_yaw_scale_rad,
        cyclist_yaw_scale_rad=cyclist_yaw_scale_rad,
    )

    yaw_scale = torch.empty(agent_type_device.shape, device=device, dtype=dtype)
    yaw_scale[agent_type_device == VEHICLE_TYPE_ID] = vehicle_scale
    yaw_scale[agent_type_device == PEDESTRIAN_TYPE_ID] = pedestrian_scale
    yaw_scale[agent_type_device == CYCLIST_TYPE_ID] = cyclist_scale
    return yaw_scale


def wrap_angle(angle: Tensor) -> Tensor:
    """Wrap angles into a stable range.

    Args:
        angle: Angles to wrap. Arbitrary shape.

    Returns:
        Tensor: Angles with the same shape as the input. Values lie in ``[-pi, pi]``.
    """
    return torch.atan2(angle.sin(), angle.cos())


def safe_sinc(x: Tensor, eps: float = 1.0e-6) -> Tensor:
    """Compute ``sin(x) / x`` safely even for small angles.

    Args:
        x: Input to compute the sinc value of. Arbitrary shape.
        eps: Near-zero threshold for switching to the Taylor branch.

    Returns:
        Tensor: Sinc values with the same shape as the input.
    """
    near_zero = x.abs() < eps
    safe_x = torch.where(near_zero, torch.ones_like(x), x)
    x2 = x * x
    return torch.where(
        near_zero,
        1.0 - x2 / 6.0 + x2 * x2 / 120.0,
        x.sin() / safe_x,
    )


def _resolve_no_slip_point_offset(
    agent_type: Tensor,
    agent_length: Tensor | None,
    *,
    vehicle_no_slip_point_ratio: float = DEFAULT_CONTROL_VEHICLE_NO_SLIP_POINT_RATIO,
    cyclist_no_slip_point_ratio: float = DEFAULT_CONTROL_CYCLIST_NO_SLIP_POINT_RATIO,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> Tensor:
    """Select the effective no-slip point offset behind the vehicle/cyclist box center."""
    vehicle_ratio, cyclist_ratio = validate_control_no_slip_ratio_config(
        vehicle_no_slip_point_ratio=vehicle_no_slip_point_ratio,
        cyclist_no_slip_point_ratio=cyclist_no_slip_point_ratio,
    )
    if agent_type.ndim != 1:
        raise ValueError(f"agent_type must have shape [N], got {tuple(agent_type.shape)}.")
    if device is None:
        device = agent_type.device
    if dtype is None:
        dtype = torch.float32

    agent_type_device = agent_type.to(device=device)
    _validate_agent_type(agent_type_device)
    offset = torch.zeros(agent_type_device.shape, device=device, dtype=dtype)

    ratio_by_agent = torch.zeros(agent_type_device.shape, device=device, dtype=dtype)
    ratio_by_agent[agent_type_device == VEHICLE_TYPE_ID] = vehicle_ratio
    ratio_by_agent[agent_type_device == CYCLIST_TYPE_ID] = cyclist_ratio
    ratio_mask = ratio_by_agent > 0.0
    if not bool(ratio_mask.any().item()):
        return offset
    if agent_length is None:
        raise ValueError(
            "agent_length is required when vehicle/cyclist no-slip point ratio > 0 for "
            "vehicle/cyclist control-space decoding."
        )
    if tuple(agent_length.shape) != tuple(agent_type.shape):
        raise ValueError(
            "agent_length must have shape [N] and match agent_type, "
            f"got {tuple(agent_length.shape)} and {tuple(agent_type.shape)}."
        )
    length = agent_length.to(device=device, dtype=dtype)
    if bool((length[ratio_mask] < 0.0).any().item()):
        raise ValueError("agent_length must be non-negative for vehicle/cyclist agents.")
    offset[ratio_mask] = ratio_by_agent[ratio_mask] * length[ratio_mask]
    return offset


def normalize_control(
    control: Tensor,
    agent_type: Tensor,
    *,
    pos_scale_m: float = DEFAULT_CONTROL_POS_SCALE_M,
    vehicle_yaw_scale_rad: float,
    pedestrian_yaw_scale_rad: float,
    cyclist_yaw_scale_rad: float,
) -> Tensor:
    """Convert controls to the Flow Matching training scale.

    Args:
        control: Controls in real-world units. Shape ``[N, ..., 3]``.
            The last dim is ``[longitudinal displacement, lateral displacement, heading change]``.
        pos_scale_m: Meter value to divide displacements by. Applied to all agents.
        agent_type: Agent types. Shape ``[N]``.
        vehicle_yaw_scale_rad: Radian value to divide vehicle yaw by.
        pedestrian_yaw_scale_rad: Radian value to divide pedestrian yaw by.
        cyclist_yaw_scale_rad: Radian value to divide cyclist yaw by.

    Returns:
        Tensor: Normalized controls. Shape ``[N, ..., 3]``.
    """
    if control.shape[-1] != CONTROL_FLOW_DIM:
        raise ValueError(f"control last dim must be 3, got {control.shape[-1]}.")

    control_norm = control.clone()
    control_norm[..., :2] = control[..., :2] / float(pos_scale_m)
    _validate_control_agent_type(control=control, agent_type=agent_type)
    yaw_scale = resolve_control_yaw_scale(
        agent_type=agent_type,
        vehicle_yaw_scale_rad=vehicle_yaw_scale_rad,
        pedestrian_yaw_scale_rad=pedestrian_yaw_scale_rad,
        cyclist_yaw_scale_rad=cyclist_yaw_scale_rad,
        dtype=control.dtype,
        device=control.device,
    )
    view_shape = (yaw_scale.shape[0],) + (1,) * (control.ndim - 2)
    control_norm[..., 2] = control[..., 2] / yaw_scale.view(view_shape)
    return control_norm


def denormalize_control(
    control_norm: Tensor,
    agent_type: Tensor,
    *,
    pos_scale_m: float = DEFAULT_CONTROL_POS_SCALE_M,
    vehicle_yaw_scale_rad: float,
    pedestrian_yaw_scale_rad: float,
    cyclist_yaw_scale_rad: float,
) -> Tensor:
    """Convert normalized controls back to real-world units.

    Args:
        control_norm: Normalized controls. Shape ``[N, ..., 3]``.
        pos_scale_m: Meter value used to normalize displacements.
        agent_type: Agent types. Shape ``[N]``.
        vehicle_yaw_scale_rad: Radian value to restore vehicle yaw with.
        pedestrian_yaw_scale_rad: Radian value to restore pedestrian yaw with.
        cyclist_yaw_scale_rad: Radian value to restore cyclist yaw with.

    Returns:
        Tensor: Controls in real-world units. Shape ``[N, ..., 3]``.
    """
    if control_norm.shape[-1] != CONTROL_FLOW_DIM:
        raise ValueError(f"control_norm last dim must be 3, got {control_norm.shape[-1]}.")

    control = control_norm.clone()
    control[..., :2] = control_norm[..., :2] * float(pos_scale_m)
    _validate_control_agent_type(control=control_norm, agent_type=agent_type)
    yaw_scale = resolve_control_yaw_scale(
        agent_type=agent_type,
        vehicle_yaw_scale_rad=vehicle_yaw_scale_rad,
        pedestrian_yaw_scale_rad=pedestrian_yaw_scale_rad,
        cyclist_yaw_scale_rad=cyclist_yaw_scale_rad,
        dtype=control_norm.dtype,
        device=control_norm.device,
    )
    view_shape = (yaw_scale.shape[0],) + (1,) * (control_norm.ndim - 2)
    control[..., 2] = control_norm[..., 2] * yaw_scale.view(view_shape)
    return control


def _decode_control_components(
    delta_s: Tensor,
    delta_n: Tensor,
    delta_head: Tensor,
    agent_type: Tensor,
    agent_length: Tensor | None,
    current_pos: Tensor | None,
    current_head: Tensor | None,
    *,
    vehicle_no_slip_point_ratio: float,
    cyclist_no_slip_point_ratio: float,
) -> tuple[Tensor, Tensor]:
    num_agent = delta_s.shape[0]
    device = delta_s.device
    dtype = delta_s.dtype
    if current_pos is None:
        roll_pos = torch.zeros((num_agent, 2), device=device, dtype=dtype)
    else:
        roll_pos = current_pos.to(device=device, dtype=dtype)
    if current_head is None:
        roll_head = torch.zeros((num_agent,), device=device, dtype=dtype)
    else:
        roll_head = current_head.to(device=device, dtype=dtype)

    if delta_s.shape[1] == 0:
        return (
            delta_s.new_zeros((num_agent, 0, 2)),
            delta_s.new_zeros((num_agent, 0)),
        )

    holonomic_mask = agent_type.to(device=device) == PEDESTRIAN_TYPE_ID
    no_slip_offset = _resolve_no_slip_point_offset(
        agent_type=agent_type,
        agent_length=agent_length,
        vehicle_no_slip_point_ratio=vehicle_no_slip_point_ratio,
        cyclist_no_slip_point_ratio=cyclist_no_slip_point_ratio,
        dtype=dtype,
        device=device,
    )

    head = wrap_angle(roll_head.unsqueeze(1) + delta_head.cumsum(dim=1))
    head_prev = torch.cat([roll_head.unsqueeze(1), head[:, :-1]], dim=1)
    cos_head = head_prev.cos()
    sin_head = head_prev.sin()
    delta_pos_ped = torch.stack(
        [
            delta_s * cos_head - delta_n * sin_head,
            delta_s * sin_head + delta_n * cos_head,
        ],
        dim=-1,
    )

    mid_head = head_prev + 0.5 * delta_head
    arc_scale = delta_s * safe_sinc(0.5 * delta_head)
    delta_pos_nonhol = torch.stack(
        [arc_scale * mid_head.cos(), arc_scale * mid_head.sin()],
        dim=-1,
    )
    current_heading_vec = torch.stack([cos_head, sin_head], dim=-1)
    next_heading_vec = torch.stack([head.cos(), head.sin()], dim=-1)
    delta_pos_nonhol = delta_pos_nonhol + no_slip_offset[:, None, None] * (
        next_heading_vec - current_heading_vec
    )

    delta_pos = torch.where(holonomic_mask[:, None, None], delta_pos_ped, delta_pos_nonhol)
    pos = roll_pos.unsqueeze(1) + delta_pos.cumsum(dim=1)
    return pos, head


def decode_control_sequence(
    control: Tensor,
    agent_type: Tensor,
    agent_length: Tensor | None = None,
    current_pos: Tensor | None = None,
    current_head: Tensor | None = None,
    *,
    vehicle_no_slip_point_ratio: float = DEFAULT_CONTROL_VEHICLE_NO_SLIP_POINT_RATIO,
    cyclist_no_slip_point_ratio: float = DEFAULT_CONTROL_CYCLIST_NO_SLIP_POINT_RATIO,
) -> tuple[Tensor, Tensor]:
    """Convert a control sequence into a pose sequence.

    Args:
        control: Controls in real-world units. Shape ``[N, T, 3]``.
            The last dim is ``[longitudinal displacement, lateral displacement, heading change]``.
        agent_type: Agent types. Shape ``[N]``.
            Must be within ``VEHICLE_TYPE_ID``, ``PEDESTRIAN_TYPE_ID``, ``CYCLIST_TYPE_ID``.
        agent_length: WOMD box length. Shape ``[N]``.
            Used when the vehicle/cyclist no-slip point offset ratio is greater than 0.
        current_pos: Start position. Shape ``[N, 2]``.
            Starts at the origin if not given.
        current_head: Start heading. Shape ``[N]``.
            Starts at 0 rad if not given.
        vehicle_no_slip_point_ratio: Multiplied by the vehicle box length to set how far
            behind the box center the no-slip point sits.
        cyclist_no_slip_point_ratio: Multiplied by the cyclist box length to set how far
            behind the box center the no-slip point sits.

    Returns:
        tuple[Tensor, Tensor]:
            Reconstructed positions and headings. Position shape ``[N, T, 2]``,
            heading shape ``[N, T]``.
    """
    if control.ndim != 3 or control.shape[-1] != CONTROL_FLOW_DIM:
        raise ValueError(f"control must have shape [N, T, 3], got {tuple(control.shape)}.")
    if agent_type.ndim != 1 or agent_type.shape[0] != control.shape[0]:
        raise ValueError(
            "agent_type must have shape [N] and match control batch, "
            f"got {tuple(agent_type.shape)} and {tuple(control.shape)}."
        )
    _validate_agent_type(agent_type)

    return _decode_control_components(
        delta_s=control[..., 0],
        delta_n=control[..., 1],
        delta_head=control[..., 2],
        agent_type=agent_type,
        agent_length=agent_length,
        current_pos=current_pos,
        current_head=current_head,
        vehicle_no_slip_point_ratio=vehicle_no_slip_point_ratio,
        cyclist_no_slip_point_ratio=cyclist_no_slip_point_ratio,
    )


def control_norm_to_pose_norm(
    control_norm: Tensor,
    agent_type: Tensor,
    agent_length: Tensor | None = None,
    *,
    pos_scale_m: float = DEFAULT_CONTROL_POS_SCALE_M,
    vehicle_yaw_scale_rad: float,
    pedestrian_yaw_scale_rad: float,
    cyclist_yaw_scale_rad: float,
    pose_pos_scale_m: float = POSE_NORM_POS_SCALE_M,
    vehicle_no_slip_point_ratio: float = DEFAULT_CONTROL_VEHICLE_NO_SLIP_POINT_RATIO,
    cyclist_no_slip_point_ratio: float = DEFAULT_CONTROL_CYCLIST_NO_SLIP_POINT_RATIO,
) -> Tensor:
    """Convert a normalized control sequence into the existing pose-space representation.

    Args:
        control_norm: Normalized control sequence. Shape ``[N, T, 3]``.
        agent_type: Agent types. Shape ``[N]``.
            Yaw denormalization uses per-agent-type scales.
        agent_length: WOMD box length. Shape ``[N]``.
            Used when the vehicle/cyclist no-slip point offset ratio is greater than 0.
        pos_scale_m: Meter value used to normalize displacements.
        vehicle_yaw_scale_rad: Radian value to restore vehicle yaw with.
        pedestrian_yaw_scale_rad: Radian value to restore pedestrian yaw with.
        cyclist_yaw_scale_rad: Radian value to restore cyclist yaw with.
        pose_pos_scale_m: Position normalization meter value of the existing pose-space Flow representation.
        vehicle_no_slip_point_ratio: No-slip point offset ratio multiplied by the vehicle box length.
        cyclist_no_slip_point_ratio: No-slip point offset ratio multiplied by the cyclist box length.

    Returns:
        Tensor: Pose representation used by the existing Flow Matching eval/inference path.
            Shape ``[N, T, 4]``, and the last dim is
            ``[x / pose_pos_scale_m, y / pose_pos_scale_m, cos(yaw), sin(yaw)]``.
    """
    if control_norm.shape[-1] != CONTROL_FLOW_DIM:
        raise ValueError(f"control_norm last dim must be 3, got {control_norm.shape[-1]}.")
    _validate_control_agent_type(control=control_norm, agent_type=agent_type)
    yaw_scale = resolve_control_yaw_scale(
        agent_type=agent_type,
        vehicle_yaw_scale_rad=vehicle_yaw_scale_rad,
        pedestrian_yaw_scale_rad=pedestrian_yaw_scale_rad,
        cyclist_yaw_scale_rad=cyclist_yaw_scale_rad,
        dtype=control_norm.dtype,
        device=control_norm.device,
    )
    pos, head = _decode_control_components(
        delta_s=control_norm[..., 0] * float(pos_scale_m),
        delta_n=control_norm[..., 1] * float(pos_scale_m),
        delta_head=control_norm[..., 2] * yaw_scale[:, None],
        agent_type=agent_type,
        agent_length=agent_length,
        current_pos=None,
        current_head=None,
        vehicle_no_slip_point_ratio=vehicle_no_slip_point_ratio,
        cyclist_no_slip_point_ratio=cyclist_no_slip_point_ratio,
    )
    return torch.stack(
        [
            pos[..., 0] / float(pose_pos_scale_m),
            pos[..., 1] / float(pose_pos_scale_m),
            head.cos(),
            head.sin(),
        ],
        dim=-1,
    )


def build_rolling_control_target(
    future_pos: Tensor,
    future_head: Tensor,
    current_pos: Tensor,
    current_head: Tensor,
    agent_type: Tensor,
    agent_length: Tensor | None = None,
    *,
    pos_scale_m: float = DEFAULT_CONTROL_POS_SCALE_M,
    vehicle_yaw_scale_rad: float,
    pedestrian_yaw_scale_rad: float,
    cyclist_yaw_scale_rad: float,
    vehicle_no_slip_point_ratio: float = DEFAULT_CONTROL_VEHICLE_NO_SLIP_POINT_RATIO,
    cyclist_no_slip_point_ratio: float = DEFAULT_CONTROL_CYCLIST_NO_SLIP_POINT_RATIO,
) -> Tensor:
    """Convert GT poses into control labels.

    Args:
        future_pos: GT future positions. Shape ``[N, T, 2]``.
        future_head: GT future headings. Shape ``[N, T]``.
        current_pos: Anchor current position. Shape ``[N, 2]``.
        current_head: Anchor current heading. Shape ``[N]``.
        agent_type: Agent types. Shape ``[N]``.
        agent_length: WOMD box length. Shape ``[N]``.
            Used when the vehicle/cyclist no-slip point offset ratio is greater than 0.
        pos_scale_m: Meter value to normalize displacements with.
        vehicle_yaw_scale_rad: Vehicle yaw normalization scale.
        pedestrian_yaw_scale_rad: Pedestrian yaw normalization scale.
        cyclist_yaw_scale_rad: Cyclist yaw normalization scale.
        vehicle_no_slip_point_ratio: Multiplied by the vehicle box length to set how far
            behind the box center the no-slip point sits.
        cyclist_no_slip_point_ratio: Multiplied by the cyclist box length to set how far
            behind the box center the no-slip point sits.

    Returns:
        Tensor: Normalized rolling control labels. Shape ``[N, T, 3]``.
            The last dim is ``[longitudinal displacement, lateral displacement, heading change]``.
    """
    if future_pos.ndim != 3 or future_pos.shape[-1] != 2:
        raise ValueError(f"future_pos must have shape [N, T, 2], got {tuple(future_pos.shape)}.")
    if tuple(future_head.shape) != tuple(future_pos.shape[:2]):
        raise ValueError(
            "future_head must have shape [N, T], "
            f"got {tuple(future_head.shape)} for future_pos {tuple(future_pos.shape)}."
        )
    if tuple(current_pos.shape) != (future_pos.shape[0], 2):
        raise ValueError(f"current_pos must have shape [N, 2], got {tuple(current_pos.shape)}.")
    if tuple(current_head.shape) != (future_pos.shape[0],):
        raise ValueError(f"current_head must have shape [N], got {tuple(current_head.shape)}.")
    if tuple(agent_type.shape) != (future_pos.shape[0],):
        raise ValueError(f"agent_type must have shape [N], got {tuple(agent_type.shape)}.")
    _validate_agent_type(agent_type)

    roll_pos = current_pos.clone()
    roll_head = current_head.clone()
    holonomic_mask = agent_type.to(device=future_pos.device) == PEDESTRIAN_TYPE_ID
    no_slip_offset = _resolve_no_slip_point_offset(
        agent_type=agent_type,
        agent_length=agent_length,
        vehicle_no_slip_point_ratio=vehicle_no_slip_point_ratio,
        cyclist_no_slip_point_ratio=cyclist_no_slip_point_ratio,
        dtype=future_pos.dtype,
        device=future_pos.device,
    )
    control_steps: list[Tensor] = []

    for step_idx in range(future_pos.shape[1]):
        target_pos = future_pos[:, step_idx]
        target_head = future_head[:, step_idx]
        source_pos = roll_pos
        source_head = roll_head
        delta_head = wrap_angle(target_head - source_head)
        delta_vec = target_pos - source_pos

        cos_head = source_head.cos()
        sin_head = source_head.sin()
        source_heading_vec = torch.stack([cos_head, sin_head], dim=-1)
        target_heading_vec = torch.stack([target_head.cos(), target_head.sin()], dim=-1)

        # pedestrian: holonomic — control carries the GT displacement in the current heading body frame as-is.
        ped_delta_s = delta_vec[:, 0] * cos_head + delta_vec[:, 1] * sin_head
        ped_delta_n = -delta_vec[:, 0] * sin_head + delta_vec[:, 1] * cos_head

        # vehicle/cyclist: non-holonomic — keep only the no-slip point's projection along h_mid.
        # This inverse decision itself defines the next virtual pose (no separate decoder call),
        # so the single nonhol_proj computation is used for both the control and the next roll_pos.
        mid_head = source_head + 0.5 * delta_head
        h_mid = torch.stack([mid_head.cos(), mid_head.sin()], dim=-1)
        source_no_slip_pos = source_pos - no_slip_offset.unsqueeze(-1) * source_heading_vec
        target_no_slip_pos = target_pos - no_slip_offset.unsqueeze(-1) * target_heading_vec
        nonhol_delta_vec = target_no_slip_pos - source_no_slip_pos
        nonhol_proj = (nonhol_delta_vec * h_mid).sum(dim=-1)
        nonhol_delta_s = nonhol_proj / safe_sinc(0.5 * delta_head)

        delta_s = torch.where(holonomic_mask, ped_delta_s, nonhol_delta_s)
        delta_n = torch.where(holonomic_mask, ped_delta_n, torch.zeros_like(ped_delta_n))
        step_control = torch.stack([delta_s, delta_n, delta_head], dim=-1)
        control_steps.append(step_control)

        nonhol_next_pos = (
            roll_pos
            + nonhol_proj.unsqueeze(-1) * h_mid
            + no_slip_offset.unsqueeze(-1) * (target_heading_vec - source_heading_vec)
        )
        roll_pos = torch.where(holonomic_mask.unsqueeze(-1), target_pos, nonhol_next_pos)
        roll_head = wrap_angle(roll_head + delta_head)

    if len(control_steps) == 0:
        return future_pos.new_zeros((future_pos.shape[0], 0, CONTROL_FLOW_DIM))
    control = torch.stack(control_steps, dim=1)
    return normalize_control(
        control=control,
        pos_scale_m=pos_scale_m,
        agent_type=agent_type,
        vehicle_yaw_scale_rad=vehicle_yaw_scale_rad,
        pedestrian_yaw_scale_rad=pedestrian_yaw_scale_rad,
        cyclist_yaw_scale_rad=cyclist_yaw_scale_rad,
    )


def build_rolling_control_target_with_round_trip_error(
    future_pos: Tensor,
    future_head: Tensor,
    current_pos: Tensor,
    current_head: Tensor,
    agent_type: Tensor,
    agent_length: Tensor | None = None,
    *,
    pos_scale_m: float = DEFAULT_CONTROL_POS_SCALE_M,
    vehicle_yaw_scale_rad: float,
    pedestrian_yaw_scale_rad: float,
    cyclist_yaw_scale_rad: float,
    vehicle_no_slip_point_ratio: float = DEFAULT_CONTROL_VEHICLE_NO_SLIP_POINT_RATIO,
    cyclist_no_slip_point_ratio: float = DEFAULT_CONTROL_CYCLIST_NO_SLIP_POINT_RATIO,
) -> tuple[Tensor, Tensor]:
    """Convert GT poses into control labels and also compute the position reconstruction error.

    Args:
        future_pos: GT future positions. Shape ``[N, T, 2]``.
        future_head: GT future headings. Shape ``[N, T]``.
        current_pos: Anchor current position. Shape ``[N, 2]``.
        current_head: Anchor current heading. Shape ``[N]``.
        agent_type: Agent types. Shape ``[N]``.
        agent_length: WOMD box length. Shape ``[N]``.
            Used when the vehicle/cyclist no-slip point offset ratio is greater than 0.
        pos_scale_m: Meter value to normalize displacements with.
        vehicle_yaw_scale_rad: Vehicle yaw normalization scale.
        pedestrian_yaw_scale_rad: Pedestrian yaw normalization scale.
        cyclist_yaw_scale_rad: Cyclist yaw normalization scale.
        vehicle_no_slip_point_ratio: No-slip point offset ratio multiplied by the vehicle box length.
        cyclist_no_slip_point_ratio: No-slip point offset ratio multiplied by the cyclist box length.

    Returns:
        tuple[Tensor, Tensor]:
            Normalized control labels and the per-step position reconstruction error.
            Shapes ``[N, T, 3]`` and ``[N, T]`` respectively.
    """
    if future_pos.ndim != 3 or future_pos.shape[-1] != 2:
        raise ValueError(f"future_pos must have shape [N, T, 2], got {tuple(future_pos.shape)}.")
    if tuple(future_head.shape) != tuple(future_pos.shape[:2]):
        raise ValueError(
            "future_head must have shape [N, T], "
            f"got {tuple(future_head.shape)} for future_pos {tuple(future_pos.shape)}."
        )
    if tuple(current_pos.shape) != (future_pos.shape[0], 2):
        raise ValueError(f"current_pos must have shape [N, 2], got {tuple(current_pos.shape)}.")
    if tuple(current_head.shape) != (future_pos.shape[0],):
        raise ValueError(f"current_head must have shape [N], got {tuple(current_head.shape)}.")
    if tuple(agent_type.shape) != (future_pos.shape[0],):
        raise ValueError(f"agent_type must have shape [N], got {tuple(agent_type.shape)}.")
    _validate_agent_type(agent_type)

    if future_pos.shape[1] == 0:
        return (
            future_pos.new_zeros((future_pos.shape[0], 0, CONTROL_FLOW_DIM)),
            future_pos.new_zeros((future_pos.shape[0], 0)),
        )

    roll_pos = current_pos.clone()
    roll_head = current_head.clone()
    holonomic_mask = agent_type.to(device=future_pos.device) == PEDESTRIAN_TYPE_ID
    no_slip_offset = _resolve_no_slip_point_offset(
        agent_type=agent_type,
        agent_length=agent_length,
        vehicle_no_slip_point_ratio=vehicle_no_slip_point_ratio,
        cyclist_no_slip_point_ratio=cyclist_no_slip_point_ratio,
        dtype=future_pos.dtype,
        device=future_pos.device,
    )
    control_steps: list[Tensor] = []
    round_trip_error_steps: list[Tensor] = []

    for step_idx in range(future_pos.shape[1]):
        target_pos = future_pos[:, step_idx]
        target_head = future_head[:, step_idx]
        source_pos = roll_pos
        source_head = roll_head
        delta_head = wrap_angle(target_head - source_head)
        delta_vec = target_pos - source_pos

        cos_head = source_head.cos()
        sin_head = source_head.sin()
        source_heading_vec = torch.stack([cos_head, sin_head], dim=-1)
        target_heading_vec = torch.stack([target_head.cos(), target_head.sin()], dim=-1)

        ped_delta_s = delta_vec[:, 0] * cos_head + delta_vec[:, 1] * sin_head
        ped_delta_n = -delta_vec[:, 0] * sin_head + delta_vec[:, 1] * cos_head

        mid_head = source_head + 0.5 * delta_head
        h_mid = torch.stack([mid_head.cos(), mid_head.sin()], dim=-1)
        source_no_slip_pos = source_pos - no_slip_offset.unsqueeze(-1) * source_heading_vec
        target_no_slip_pos = target_pos - no_slip_offset.unsqueeze(-1) * target_heading_vec
        nonhol_delta_vec = target_no_slip_pos - source_no_slip_pos
        nonhol_proj = (nonhol_delta_vec * h_mid).sum(dim=-1)
        nonhol_delta_s = nonhol_proj / safe_sinc(0.5 * delta_head)

        delta_s = torch.where(holonomic_mask, ped_delta_s, nonhol_delta_s)
        delta_n = torch.where(holonomic_mask, ped_delta_n, torch.zeros_like(ped_delta_n))
        control_steps.append(torch.stack([delta_s, delta_n, delta_head], dim=-1))

        nonhol_next_pos = (
            roll_pos
            + nonhol_proj.unsqueeze(-1) * h_mid
            + no_slip_offset.unsqueeze(-1) * (target_heading_vec - source_heading_vec)
        )
        roll_pos = torch.where(holonomic_mask.unsqueeze(-1), target_pos, nonhol_next_pos)
        roll_head = wrap_angle(roll_head + delta_head)
        round_trip_error_steps.append(torch.linalg.vector_norm(roll_pos - target_pos, dim=-1))

    control = torch.stack(control_steps, dim=1)
    control_norm = normalize_control(
        control=control,
        pos_scale_m=pos_scale_m,
        agent_type=agent_type,
        vehicle_yaw_scale_rad=vehicle_yaw_scale_rad,
        pedestrian_yaw_scale_rad=pedestrian_yaw_scale_rad,
        cyclist_yaw_scale_rad=cyclist_yaw_scale_rad,
    )
    return control_norm, torch.stack(round_trip_error_steps, dim=1)
