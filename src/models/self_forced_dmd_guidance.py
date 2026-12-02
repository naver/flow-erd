# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import math

import torch
from torch import Tensor

from src.controls.kinematics import CONTROL_FLOW_DIM, PEDESTRIAN_TYPE_ID


def build_active_control_mask(
    *,
    agent_type: Tensor,
    flow_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Select only the control axes that self-forced DMD actually executes.

    Args:
        agent_type: Packed agent type. Shape is ``[n_valid_agent]``.
        flow_dim: Last dimension of the flow state.
        device: Device of the returned tensor.
        dtype: Dtype of the returned tensor.
    Returns:
        Tensor: Active mask of shape ``[n_valid_agent, 1, flow_dim]``.
    """
    if int(flow_dim) != CONTROL_FLOW_DIM:
        raise ValueError(f"flow_dim must be {CONTROL_FLOW_DIM}, got {flow_dim}.")
    if agent_type.ndim != 1:
        raise ValueError(f"agent_type must have shape [n_valid_agent], got {tuple(agent_type.shape)}.")

    active_mask = torch.ones((agent_type.shape[0], 1, CONTROL_FLOW_DIM), device=device, dtype=dtype)
    non_holonomic = agent_type.to(device=device) != PEDESTRIAN_TYPE_ID
    active_mask[non_holonomic, :, 1] = 0.0
    return active_mask


def active_control_dmd_surrogate_loss(
    committed_path_norm: Tensor,
    dmd_direction: Tensor,
    active_mask: Tensor | None = None,
    dmd_injection_scale: float | Tensor = 1.0,
    eps: float = 1.0e-6,
) -> tuple[Tensor, Tensor]:
    """Active-axis surrogate loss that injects the DMD direction as a detached target.

    Args:
        committed_path_norm: Path/control ``X`` executed by the generator via self-rollout.
        dmd_direction: Direction ``D`` built from the teacher/generated-estimator difference.
        active_mask: Mask of axes that affect execution. ``None`` uses all axes.
        dmd_injection_scale: Coefficient of the DMD direction injected into the detached target.
        eps: Denominator stabilization value.

    Returns:
        tuple[Tensor, Tensor]: ``(loss, detached_target)``.
    """
    expected_shape = tuple(committed_path_norm.shape)
    if tuple(dmd_direction.shape) != expected_shape:
        raise ValueError(
            "dmd_direction shape must match committed_path_norm shape: "
            f"expected={expected_shape}, actual={tuple(dmd_direction.shape)}."
        )
    if committed_path_norm.ndim != 3:
        raise ValueError(
            "committed_path_norm must have shape [n_valid_agent, path_steps, flow_dim], "
            f"got {expected_shape}."
        )

    if isinstance(dmd_injection_scale, Tensor):
        injection_scale = dmd_injection_scale.to(
            device=committed_path_norm.device,
            dtype=committed_path_norm.dtype,
        )
    else:
        injection_scale = torch.as_tensor(
            float(dmd_injection_scale),
            device=committed_path_norm.device,
            dtype=committed_path_norm.dtype,
        )
    target_path_norm = (committed_path_norm + dmd_direction * injection_scale).detach()
    if committed_path_norm.shape[0] == 0:
        return committed_path_norm.sum() * 0.0, target_path_norm

    diff_square = (committed_path_norm.float() - target_path_norm.float()).square()
    if active_mask is None:
        loss = 0.5 * diff_square.flatten(1).mean(dim=1).mean()
        return loss, target_path_norm

    active = active_mask.to(device=committed_path_norm.device, dtype=diff_square.dtype)
    try:
        active = active.expand_as(diff_square)
    except RuntimeError as exc:
        raise ValueError(
            "active_mask must be broadcastable to committed_path_norm shape: "
            f"mask={tuple(active_mask.shape)}, path={expected_shape}."
        ) from exc

    denom = active.flatten(1).sum(dim=1).clamp_min(float(eps))
    per_agent_loss = (diff_square * active).flatten(1).sum(dim=1) / denom
    return 0.5 * per_agent_loss.mean(), target_path_norm


def resolve_self_forced_entropy_beta(config: object | None) -> float:
    """Resolve ERD entropy temperature beta from self-forced config."""
    if config is None:
        return 1.0
    getter = getattr(config, "get", None)
    if callable(getter):
        raw_beta = getter("entropy_beta", getter("dmd_beta", getter("beta", 1.0)))
    else:
        raw_beta = getattr(
            config,
            "entropy_beta",
            getattr(config, "dmd_beta", getattr(config, "beta", 1.0)),
        )
    if raw_beta is None:
        raw_beta = 1.0
    beta = float(raw_beta)
    if not 0.0 < beta <= 1.0:
        raise ValueError(
            "self_forced.entropy_beta must satisfy 0 < beta <= 1, "
            f"got {beta}."
        )
    return beta


def _expand_tau_for_clean_prior(tau: Tensor, reference: Tensor) -> Tensor:
    tau_tensor = tau.to(device=reference.device, dtype=reference.dtype)
    batch_size = int(reference.shape[0])
    if tau_tensor.ndim == 0:
        tau_tensor = tau_tensor.expand(batch_size)
    elif tuple(tau_tensor.shape) != (batch_size,):
        raise ValueError(
            "tau must have shape [] or [n_valid_agent] when entropy_beta < 1, "
            f"got {tuple(tau_tensor.shape)} for n_valid_agent={batch_size}."
        )
    return tau_tensor.view(batch_size, *([1] * (reference.dim() - 1)))


def build_clean_dmd_direction(
    committed_path_norm: Tensor,
    target_clean_norm: Tensor,
    generated_clean_norm: Tensor,
    noisy_path_norm: Tensor | None = None,
    tau: Tensor | None = None,
    active_mask: Tensor | None = None,
    normalizer_eps: float = 0.05,
    beta: float = 1.0,
    entropy_beta: float | None = None,
    channel_mask: Tensor | None = None,
) -> Tensor:
    """Build the clean-DMD direction on active axes only.

    Args:
        committed_path_norm: Path actually executed closed-loop by the generator.
            Shape is ``[n_valid_agent, flow_window_steps, 4]``.
        target_clean_norm: Clean path estimated by the frozen teacher from the
            same noisy path. Shape is ``[n_valid_agent, flow_window_steps, 4]``.
        generated_clean_norm: Clean path estimated by the generated estimator
            from the same noisy path.
            Shape is ``[n_valid_agent, flow_window_steps, 4]``.
        active_mask: Optional active-axis mask. Its shape, e.g.
            ``[n_valid_agent, 1, C]``, must be broadcastable to
            ``committed_path_norm``.
        normalizer_eps: Minimum value of the absolute-mean stable scale.
        beta: Tempering coefficient for the teacher score direction. ``1.0``
            gives regular DMD; ``0 < beta < 1`` gives tempered-DMD where only
            the teacher direction is weakened.

    Returns:
        Tensor: Bounded DMD direction to add to the current committed path.
        Shape is ``[n_valid_agent, flow_window_steps, 4]``.

    Notes:
        With ``beta=1`` this function uses the teacher-estimator clean estimate
        difference ``R`` as the base DMD direction. With ``beta<1`` only the
        teacher score direction relative to the noisy/committed state is
        tempered, using ``beta * (T - X) - (G - X)``. In control-space
        non-holonomic DMD, the lateral axis of vehicles/cyclists is removed by
        the active mask.
    """
    beta_value = float(beta if entropy_beta is None else entropy_beta)
    if not math.isfinite(beta_value) or beta_value <= 0.0 or beta_value > 1.0:
        raise ValueError(
            "self-forced DMD beta must be finite and in the interval (0, 1], "
            f"got {beta_value!r}."
        )

    expected_shape = tuple(committed_path_norm.shape)
    if tuple(target_clean_norm.shape) != expected_shape:
        raise ValueError(
            "target_clean_norm shape must match committed_path_norm shape: "
            f"expected={expected_shape}, actual={tuple(target_clean_norm.shape)}."
        )
    if tuple(generated_clean_norm.shape) != expected_shape:
        raise ValueError(
            "generated_clean_norm shape must match committed_path_norm shape: "
            f"expected={expected_shape}, actual={tuple(generated_clean_norm.shape)}."
        )
    if committed_path_norm.dim() < 2:
        raise ValueError(
            "committed_path_norm must have at least agent and path dimensions, "
            f"got shape={expected_shape}."
        )

    committed = committed_path_norm.float()
    target_clean = target_clean_norm.float()
    generated_clean = generated_clean_norm.float()
    if entropy_beta is not None and beta_value < 1.0:
        if noisy_path_norm is None or tau is None:
            raise ValueError(
                "noisy_path_norm and tau are required when entropy_beta < 1."
            )
        if tuple(noisy_path_norm.shape) != expected_shape:
            raise ValueError(
                "noisy_path_norm shape must match committed_path_norm shape: "
                f"expected={expected_shape}, actual={tuple(noisy_path_norm.shape)}."
            )

    if committed.shape[0] == 0:
        return torch.zeros_like(committed_path_norm)

    reduce_dims = tuple(range(1, committed.dim()))
    if active_mask is None and channel_mask is None:
        active = None
        active_count = torch.full(
            (committed.shape[0],) + (1,) * (committed.dim() - 1),
            float(committed[0].numel()),
            device=committed.device,
            dtype=committed.dtype,
        )
    else:
        active = torch.ones_like(committed)
        if active_mask is not None:
            active_input = active_mask.to(device=committed.device, dtype=committed.dtype)
            try:
                active = active * active_input.expand_as(committed)
            except RuntimeError as exc:
                raise ValueError(
                    "active_mask must be broadcastable to committed_path_norm shape: "
                    f"mask={tuple(active_mask.shape)}, path={expected_shape}."
                ) from exc
        if channel_mask is not None:
            channel_input = channel_mask.to(device=committed.device, dtype=committed.dtype)
            try:
                active = active * channel_input.expand_as(committed)
            except RuntimeError as exc:
                raise ValueError(
                    "channel_mask must be broadcastable to committed_path_norm shape: "
                    f"mask={tuple(channel_mask.shape)}, path={expected_shape}."
                ) from exc
        active_count = active.sum(dim=reduce_dims, keepdim=True).clamp_min(1.0)

    if entropy_beta is not None and beta_value < 1.0:
        assert noisy_path_norm is not None and tau is not None
        noisy = noisy_path_norm.to(device=committed.device, dtype=committed.dtype)
        tau_view = _expand_tau_for_clean_prior(tau, committed)
        clean_prior = noisy / tau_view.clamp_min(torch.finfo(committed.dtype).eps)
        teacher_estimator_delta = (
            beta_value * target_clean
            + (1.0 - beta_value) * clean_prior
            - generated_clean
        )
    elif beta_value == 1.0:
        teacher_estimator_delta = target_clean - generated_clean
    else:
        teacher_estimator_delta = (
            beta_value * (target_clean - committed)
            - (generated_clean - committed)
        )
    generator_teacher_delta = committed - target_clean
    if active is not None:
        teacher_estimator_delta = teacher_estimator_delta * active
        generator_teacher_delta = generator_teacher_delta * active

    per_agent_abs_sum = generator_teacher_delta.abs().sum(dim=reduce_dims, keepdim=False)
    per_agent_active_count = active_count.reshape(-1)
    generator_teacher_abs_mean = per_agent_abs_sum / per_agent_active_count
    generator_teacher_abs_mean = generator_teacher_abs_mean.reshape(
        (committed.shape[0],) + (1,) * (committed.dim() - 1)
    )
    min_scale = torch.as_tensor(
        float(normalizer_eps),
        device=committed.device,
        dtype=committed.dtype,
    )
    stable_scale = torch.maximum(
        generator_teacher_abs_mean,
        min_scale,
    )
    direction = teacher_estimator_delta / stable_scale

    if active is not None:
        direction = direction * active
    direction = torch.nan_to_num(
        direction,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return direction.to(dtype=committed_path_norm.dtype)
