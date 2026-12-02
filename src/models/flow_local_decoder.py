# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.common.geometry import safe_angle_from_2d_vector, wrap_angle
from src.common.rollout import transform_to_global
from src.controls.kinematics import (
    DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD,
    control_norm_to_pose_norm,
    validate_control_no_slip_ratio_config,
    validate_control_yaw_scale_config,
)


# On sm_80 (A100) the flash / memory-efficient SDPA kernels inside
# `nn.MultiheadAttention` can exceed their grid-dim limit on large
# batches with many agents, causing
# `RuntimeError: CUDA error: invalid configuration argument` even when VRAM
# is not close to full. `ChunkStepRefiner` only attends over seq_len=5, so
# forcing the math SDPA kernel here is cheap and avoids that failure mode.
_SDPA_SAFE_BACKENDS = [SDPBackend.MATH]


@dataclass
class FlowSample:
    x_t: torch.Tensor
    target: torch.Tensor
    tau: torch.Tensor


class FlowODE:
    """Flow matching helper with backward-compatible linear/OT paths.

    Notes:
        - ``path_type="linear"`` reproduces the current repo behavior:
          ``x_t = (1 - t) * x_0 + t * x_1`` and ``v = x_1 - x_0``.
        - ``path_type="ot"`` uses the affine OT path used in FM papers:
          ``x_t = sigma_t * x_0 + t * x_1``,
          ``sigma_t = 1 - (1 - sigma_min) * t``,
          ``v = x_1 - (1 - sigma_min) * x_0``.

    With ``sigma_min = 0``, the OT path reduces exactly to the current linear path.
    """

    def __init__(
        self,
        path_type: str = "ot",
        sigma_min: float = 1e-3,
    ) -> None:
        if path_type not in {"linear", "ot"}:
            raise ValueError(f"Unsupported path_type: {path_type}")
        if not 0.0 <= sigma_min < 1.0:
            raise ValueError("sigma_min must satisfy 0 <= sigma_min < 1")

        self.eps = 1.0e-3
        self.path_type = path_type
        self.sigma_min = sigma_min

    def _beta(self) -> float:
        if self.path_type == "linear":
            return 1.0
        return 1.0 - self.sigma_min

    def _sigma_t(self, tau: torch.Tensor) -> torch.Tensor:
        beta = self._beta()
        return 1.0 - beta * tau

    def _expand_tau_bound(
        self,
        bound: float | torch.Tensor | None,
        clean: torch.Tensor,
        default_value: float,
        name: str,
    ) -> torch.Tensor:
        """Expands a tau lower or upper bound to the batch length.

        Args:
            bound: Scalar or per-path value. If a tensor, shape ``[]`` or
                ``[n_path]``.
            clean: Clean path. Shape ``[n_path, n_step, 4]``.
            default_value: Scalar fallback used when ``bound`` is missing.
            name: Name used in error messages.

        Returns:
            torch.Tensor: Per-path tau bound. Shape ``[n_path]``.
        """
        batch_size = int(clean.shape[0])
        if bound is None:
            return clean.new_full((batch_size,), float(default_value))
        if torch.is_tensor(bound):
            bound_tensor = bound.to(device=clean.device, dtype=clean.dtype)
            if bound_tensor.ndim == 0:
                return bound_tensor.expand(batch_size)
            if tuple(bound_tensor.shape) != (batch_size,):
                raise ValueError(
                    f"{name} must have shape [] or [n_path], "
                    f"got {tuple(bound_tensor.shape)} for n_path={batch_size}."
                )
            return bound_tensor
        return clean.new_full((batch_size,), float(bound))

    def _sample_tau(
        self,
        clean: torch.Tensor,
        tau_low: float | torch.Tensor | None = None,
        tau_high: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Samples a tau per clean path within the given interval.

        Args:
            clean: Clean path. Shape ``[n_path, n_step, 4]``.
            tau_low: Lower tau bound. ``None`` uses ``eps``. If a tensor,
                shape ``[]`` or ``[n_path]``.
            tau_high: Upper tau bound. ``None`` uses ``1``. If a tensor,
                shape ``[]`` or ``[n_path]``.

        Returns:
            torch.Tensor: Per-path tau. Shape ``[n_path]``.
        """
        low = self._expand_tau_bound(
            bound=tau_low,
            clean=clean,
            default_value=float(self.eps),
            name="tau_low",
        )
        high = self._expand_tau_bound(
            bound=tau_high,
            clean=clean,
            default_value=1.0,
            name="tau_high",
        )
        low = low.clamp(min=float(self.eps), max=1.0)
        high = high.clamp(min=float(self.eps), max=1.0)
        if torch.any(high <= low):
            raise ValueError("tau_high must be larger than tau_low for every path.")
        unit = torch.rand(clean.shape[0], device=clean.device, dtype=clean.dtype)
        return low + unit * (high - low)

    def sample(
        self,
        clean: torch.Tensor,
        target_type: str = "velocity",
        tau_low: float | torch.Tensor | None = None,
        tau_high: float | torch.Tensor | None = None,
    ) -> FlowSample:
        """Mixes noise into a clean path to build a flow matching training sample.

        Args:
            clean: Clean path. Shape ``[n_path, n_step, 4]``.
            target_type: Only ``"velocity"`` is supported for now.
            tau_low: Lower tau bound. ``None`` uses the global lower bound ``eps``.
                If a tensor, shape ``[]`` or ``[n_path]``.
            tau_high: Upper tau bound. ``None`` uses the global upper bound ``1``.
                If a tensor, shape ``[]`` or ``[n_path]``.

        Returns:
            FlowSample: Holds the noisy path, target velocity, and tau. ``x_t``
            and ``target`` have shape ``[n_path, n_step, 4]``; ``tau`` has shape
            ``[n_path]``.
        """
        if target_type != "velocity":
            raise ValueError(f"Unsupported target_type: {target_type}")

        tau = self._sample_tau(clean=clean, tau_low=tau_low, tau_high=tau_high)
        noise = torch.randn_like(clean)
        view_tau = tau.view(-1, 1, 1)
        view_sigma = self._sigma_t(tau).view(-1, 1, 1)
        beta = self._beta()
        x_t = view_sigma * noise + view_tau * clean
        target = clean - beta * noise
        return FlowSample(x_t=x_t, target=target, tau=tau)

    def predict_clean_from_velocity(
        self,
        x_t: torch.Tensor,
        velocity: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        beta = self._beta()
        sigma_t = self._sigma_t(tau).view(-1, 1, 1)
        return beta * x_t + sigma_t * velocity

    def generate(
        self,
        x_init: torch.Tensor,
        model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        steps: int,
        backprop_last_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Generates a normalized future via ODE sampling.

        Args:
            x_init: Initial noise state. Shape ``[n_valid_anchor, 20, 4]``.
            model_fn: Function returning velocity given the current state and time ``tau``.
                Input shapes: ``x_t=[n_valid_anchor, 20, 4]``, ``tau=[n_valid_anchor]``.
            steps: Total number of denoising grid steps.
            backprop_last_k: How many trailing steps keep gradients.
                ``None`` backpropagates through all steps.

        Returns:
            torch.Tensor: Normalized future. Shape ``[n_valid_anchor, 20, 4]``.
        """
        steps = int(steps)
        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}.")

        x_t = x_init
        t0 = self.eps
        dt = (1.0 - t0) / float(steps)

        if backprop_last_k is None or int(backprop_last_k) >= int(steps):
            grad_start_step = 0
        else:
            grad_start_step = max(0, int(steps) - max(0, int(backprop_last_k)))

        for i in range(steps):
            t = t0 + i * dt
            tau = x_t.new_full((x_t.shape[0],), t)
            use_grad = i >= grad_start_step
            if use_grad:
                x_t = self._euler_step(
                    x_t=x_t,
                    tau=tau,
                    dt=dt,
                    model_fn=model_fn,
                )
            else:
                with torch.no_grad():
                    x_t = self._euler_step(
                        x_t=x_t,
                        tau=tau,
                        dt=dt,
                        model_fn=model_fn,
                    )
                x_t = x_t.detach()
        return x_t

    def _euler_step(
        self,
        x_t: torch.Tensor,
        tau: torch.Tensor,
        dt: float,
        model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Integrates a single ODE step.

        Args:
            x_t: Current state. Shape ``[n_valid_anchor, 20, 4]``.
            tau: Current time. Shape ``[n_valid_anchor]``.
            dt: Length of this step.
            model_fn: Velocity prediction function.

        Returns:
            torch.Tensor: Next state. Shape ``[n_valid_anchor, 20, 4]``.
        """
        velocity = model_fn(x_t, tau)
        return x_t + dt * velocity


class AnchorContextProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, anchor_hidden: torch.Tensor) -> torch.Tensor:
        return self.net(anchor_hidden)


class NormalizedNoisyFutureEncoder(nn.Module):
    def __init__(
        self,
        flow_dim: int,
        num_chunks: int = 4,
        chunk_size: int = 5,
        flow_state_dim: int = 4,
    ) -> None:
        super().__init__()
        self.flow_dim = flow_dim
        self.num_chunks = num_chunks
        self.chunk_size = chunk_size
        self.num_steps = num_chunks * chunk_size
        self.flow_state_dim = int(flow_state_dim)

        self.step_proj = nn.Linear(self.flow_state_dim, flow_dim)
        self.step_embed = nn.Embedding(self.num_steps, flow_dim)
        self.tau_mlp = nn.Sequential(
            nn.Linear(1, flow_dim),
            nn.SiLU(),
            nn.Linear(flow_dim, flow_dim),
        )
        self.chunk_pool = nn.Sequential(
            nn.Linear(flow_dim, flow_dim),
            nn.SiLU(),
            nn.Linear(flow_dim, flow_dim),
        )

    def forward(
        self,
        x_t_norm: torch.Tensor,
        tau: torch.Tensor,
        future_valid_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        batch_size = x_t_norm.shape[0]
        if x_t_norm.shape[1] != self.num_steps:
            raise ValueError(
                "NormalizedNoisyFutureEncoder expected "
                f"{self.num_steps} future steps, got {x_t_norm.shape[1]}."
            )
        if x_t_norm.shape[-1] != self.flow_state_dim:
            raise ValueError(
                "NormalizedNoisyFutureEncoder expected last dim "
                f"{self.flow_state_dim}, got {x_t_norm.shape[-1]}."
            )

        tau_emb = self.tau_mlp(tau.unsqueeze(-1))
        step_tokens = self.step_proj(x_t_norm)
        step_ids = torch.arange(self.num_steps, device=x_t_norm.device)
        step_tokens = step_tokens + self.step_embed(step_ids).unsqueeze(0)
        step_tokens = step_tokens + tau_emb.unsqueeze(1)

        if future_valid_mask is not None:
            if tuple(future_valid_mask.shape) != tuple(x_t_norm.shape[:2]):
                raise ValueError(
                    "future_valid_mask shape must match x_t_norm first two dimensions: "
                    f"expected={tuple(x_t_norm.shape[:2])}, actual={tuple(future_valid_mask.shape)}."
                )
            future_valid_mask = future_valid_mask.to(device=x_t_norm.device, dtype=torch.bool)

        step_tokens = step_tokens.view(
            batch_size,
            self.num_chunks,
            self.chunk_size,
            self.flow_dim,
        )
        if future_valid_mask is None:
            chunk_tokens = self.chunk_pool(step_tokens.mean(dim=2))
            return step_tokens, chunk_tokens, tau_emb, None, None

        step_valid_mask = future_valid_mask.view(batch_size, self.num_chunks, self.chunk_size)
        step_valid_float = step_valid_mask.to(dtype=step_tokens.dtype).unsqueeze(-1)
        step_tokens = step_tokens * step_valid_float

        valid_count = step_valid_float.sum(dim=2).clamp_min(1.0)
        chunk_tokens = self.chunk_pool(step_tokens.sum(dim=2) / valid_count)
        chunk_valid_mask = step_valid_mask.any(dim=2)
        chunk_tokens = chunk_tokens * chunk_valid_mask.to(dtype=chunk_tokens.dtype).unsqueeze(-1)
        return step_tokens, chunk_tokens, tau_emb, future_valid_mask, chunk_valid_mask


class HalfSecondChunkMixerBlock(nn.Module):
    def __init__(self, flow_dim: int, num_heads: int) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(flow_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=flow_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.cond_mlp = nn.Sequential(
            nn.Linear(flow_dim * 2, flow_dim * 2),
            nn.SiLU(),
            nn.Linear(flow_dim * 2, flow_dim * 3),
        )

        self.mlp_norm = nn.LayerNorm(flow_dim)
        self.mlp = nn.Sequential(
            nn.Linear(flow_dim, flow_dim * 2),
            nn.SiLU(),
            nn.Linear(flow_dim * 2, flow_dim),
        )

    def _modulate(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, bias, gate = cond.chunk(3, dim=-1)
        return x + torch.sigmoid(gate).unsqueeze(1) * (
            x * (1.0 + scale.unsqueeze(1)) + bias.unsqueeze(1)
        )

    def _build_safe_key_padding_mask(self, chunk_valid_mask: torch.Tensor) -> torch.Tensor:
        key_padding_mask = ~chunk_valid_mask.bool()
        all_masked = key_padding_mask.all(dim=1)
        key_padding_mask = key_padding_mask & ~all_masked.unsqueeze(1)
        return key_padding_mask

    def forward(
        self,
        chunk_tokens: torch.Tensor,
        context: torch.Tensor,
        tau_emb: torch.Tensor,
        chunk_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_in = self.attn_norm(chunk_tokens)
        # Force math SDPA kernel: H100's flash/mem-efficient kernels save
        # uninitialized memory as placeholders, which backward later reads as
        # NaN and propagates into encoder weight gradients (silently corrupting
        # training). ChunkStepRefiner uses the same guard for the same reason.
        with sdpa_kernel(_SDPA_SAFE_BACKENDS):
            if chunk_valid_mask is None:
                attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
            else:
                attn_out, _ = self.attn(
                    attn_in,
                    attn_in,
                    attn_in,
                    key_padding_mask=self._build_safe_key_padding_mask(chunk_valid_mask),
                    need_weights=False,
                )
        chunk_tokens = chunk_tokens + attn_out
        if chunk_valid_mask is not None:
            chunk_tokens = chunk_tokens * chunk_valid_mask.to(dtype=chunk_tokens.dtype).unsqueeze(-1)

        cond = self.cond_mlp(torch.cat([context, tau_emb], dim=-1))
        mlp_in = self._modulate(self.mlp_norm(chunk_tokens), cond)
        chunk_tokens = chunk_tokens + self.mlp(mlp_in)
        if chunk_valid_mask is not None:
            chunk_tokens = chunk_tokens * chunk_valid_mask.to(dtype=chunk_tokens.dtype).unsqueeze(-1)
        return chunk_tokens


class ChunkStepRefiner(nn.Module):
    def __init__(self, flow_dim: int, num_heads: int) -> None:
        super().__init__()
        self.context_proj = nn.Linear(flow_dim, flow_dim)
        self.pre_proj = nn.Linear(flow_dim, flow_dim)

        self.attn_norm = nn.LayerNorm(flow_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=flow_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.mlp_norm = nn.LayerNorm(flow_dim)
        self.mlp = nn.Sequential(
            nn.Linear(flow_dim, flow_dim * 2),
            nn.SiLU(),
            nn.Linear(flow_dim * 2, flow_dim),
        )

    def _build_safe_step_key_padding_mask(
        self,
        step_valid_mask: torch.Tensor,
        batch_size: int,
        num_chunks: int,
        chunk_size: int,
    ) -> torch.Tensor:
        expected_shape = (batch_size, num_chunks * chunk_size)
        if tuple(step_valid_mask.shape) != expected_shape:
            raise ValueError(
                "step_valid_mask shape must match flattened future steps: "
                f"expected={expected_shape}, actual={tuple(step_valid_mask.shape)}."
            )
        key_padding_mask = ~step_valid_mask.view(batch_size, num_chunks, chunk_size).reshape(
            batch_size * num_chunks,
            chunk_size,
        ).bool()
        all_masked = key_padding_mask.all(dim=1)
        key_padding_mask = key_padding_mask & ~all_masked.unsqueeze(1)
        return key_padding_mask

    def forward(
        self,
        step_tokens: torch.Tensor,
        chunk_tokens: torch.Tensor,
        context: torch.Tensor,
        step_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, num_chunks, chunk_size, dim = step_tokens.shape

        step_tokens = step_tokens + chunk_tokens.unsqueeze(2)
        step_tokens = step_tokens + self.context_proj(context).view(batch_size, 1, 1, dim)
        step_tokens = self.pre_proj(step_tokens)

        step_tokens = step_tokens.view(batch_size * num_chunks, chunk_size, dim)
        attn_in = self.attn_norm(step_tokens)
        with sdpa_kernel(_SDPA_SAFE_BACKENDS):
            if step_valid_mask is None:
                attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
            else:
                attn_out, _ = self.attn(
                    attn_in,
                    attn_in,
                    attn_in,
                    key_padding_mask=self._build_safe_step_key_padding_mask(
                        step_valid_mask=step_valid_mask,
                        batch_size=batch_size,
                        num_chunks=num_chunks,
                        chunk_size=chunk_size,
                    ),
                    need_weights=False,
                )
        step_tokens = step_tokens + attn_out
        step_tokens = step_tokens + self.mlp(self.mlp_norm(step_tokens))
        step_tokens = step_tokens.view(batch_size, num_chunks * chunk_size, dim)
        if step_valid_mask is not None:
            step_tokens = step_tokens * step_valid_mask.to(dtype=step_tokens.dtype).unsqueeze(-1)
        return step_tokens


class FlowVelocityHead(nn.Module):
    def __init__(self, flow_dim: int, flow_state_dim: int = 4) -> None:
        super().__init__()
        self.flow_state_dim = int(flow_state_dim)
        self.net = nn.Sequential(
            nn.Linear(flow_dim, flow_dim),
            nn.SiLU(),
            nn.Linear(flow_dim, self.flow_state_dim),
        )

    def forward(self, step_tokens: torch.Tensor) -> torch.Tensor:
        return self.net(step_tokens)


class HierarchicalFlowDecoder(nn.Module):
    def __init__(
        self,
        context_dim: int,
        flow_dim: int,
        num_future_steps: int = 20,
        num_chunk_heads: int = 4,
        num_chunk_layers: int = 2,
        chunk_size: int = 5,
        flow_state_dim: int = 4,
    ) -> None:
        super().__init__()
        if int(num_future_steps) <= 0:
            raise ValueError(f"num_future_steps must be positive, got {num_future_steps}.")
        if int(chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        if int(num_future_steps) % int(chunk_size) != 0:
            raise ValueError(
                "num_future_steps must be divisible by chunk_size, "
                f"got {num_future_steps} and {chunk_size}."
            )
        num_chunks = int(num_future_steps) // int(chunk_size)
        self.context_projector = AnchorContextProjector(context_dim, flow_dim)
        self.flow_state_dim = int(flow_state_dim)
        self.noisy_future_encoder = NormalizedNoisyFutureEncoder(
            flow_dim=flow_dim,
            num_chunks=num_chunks,
            chunk_size=int(chunk_size),
            flow_state_dim=self.flow_state_dim,
        )
        self.chunk_mixers = nn.ModuleList(
            [
                HalfSecondChunkMixerBlock(flow_dim=flow_dim, num_heads=num_chunk_heads)
                for _ in range(num_chunk_layers)
            ]
        )
        self.step_refiner = ChunkStepRefiner(
            flow_dim=flow_dim,
            num_heads=num_chunk_heads,
        )
        self.velocity_head = FlowVelocityHead(flow_dim=flow_dim, flow_state_dim=self.flow_state_dim)

    def _run_chunk_mixer(
        self,
        block: HalfSecondChunkMixerBlock,
        chunk_tokens: torch.Tensor,
        context: torch.Tensor,
        tau_emb: torch.Tensor,
        chunk_valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return block(
            chunk_tokens=chunk_tokens,
            context=context,
            tau_emb=tau_emb,
            chunk_valid_mask=chunk_valid_mask,
        )

    def _run_step_refiner(
        self,
        step_tokens: torch.Tensor,
        chunk_tokens: torch.Tensor,
        context: torch.Tensor,
        step_valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.step_refiner(
            step_tokens=step_tokens,
            chunk_tokens=chunk_tokens,
            context=context,
            step_valid_mask=step_valid_mask,
        )

    def forward(
        self,
        anchor_hidden: torch.Tensor,
        x_t_norm: torch.Tensor,
        tau: torch.Tensor,
        future_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        anchor_hidden : (N, H) -> context : (N, D)
        """
        context = self.context_projector(anchor_hidden)
        """
        x_t_norm : [B, 20, 4]
        tau : [B]
        
        Intermediates
            tau_emb : (B, D) # MLP
            step_tokens : (B, 20, 4) -> (B, 20, D)
                - step_ids : adds "which future step this token is" info to step_tokens
            step_tokens = step_tokens + tau_emb.unsqueeze(1) : (B, 20, D)
            step_tokens = step_tokens.view(B, 4, 5, D) [B, 20, D] -> [B, 4, 5, D]
            chunk_tokens : [B, 4, D]
        """
        (
            step_tokens,
            chunk_tokens,
            tau_emb,
            step_valid_mask,
            chunk_valid_mask,
        ) = self.noisy_future_encoder(
            x_t_norm=x_t_norm,
            tau=tau,
            future_valid_mask=future_valid_mask,
        )
        """
        The 4 half-second chunks ( chunk_tokens ) exchange information with each other
        
        Inject anchor context + current diffusion time (tau) as conditioning
            input: context : (N, D) / tau_emb : (B, D)
            concatenated : (B, 2D) # "past-to-present + map + agent-interaction info" + "future noising level"
            (B, 2D) -> (B, 3D) -> scale, bias, gate = cond.chunk(3, dim=-1): each [B, D]
            
            apply scale, bias, gate to chunk_tokens (applied uniformly per chunk)
            chunk_tokens : (B, 4, D)
            
            
        """
        for block in self.chunk_mixers:
            chunk_tokens = self._run_chunk_mixer(
                block=block,
                chunk_tokens=chunk_tokens,
                context=context,
                tau_emb=tau_emb,
                chunk_valid_mask=chunk_valid_mask,
            )
        """
        input
            step_tokens : (B, 20, D)
            chunk_tokens : (B, 4, D)
            context : (B, D)
        Logic
            add chunk_tokens to step_tokens
            add context to step_tokens
            
            per-chunk local self-attention (each segment attends only among its 5 steps)
        
        output
            step_tokens : (b, 20, D)
        """
        step_tokens = self._run_step_refiner(
            step_tokens=step_tokens,
            chunk_tokens=chunk_tokens,
            context=context,
            step_valid_mask=step_valid_mask,
        )
        """
        output : (B, 20, 4)
        """
        return self.velocity_head(step_tokens)


class ContinuousCommitBridge:
    """Convert continuous FM output into the raw closed-loop execution state."""

    def __init__(
        self,
        commit_steps: int = 5,
        pos_scale_m: float = 20.0,
        control_pos_scale_m: float = 1.0,
        control_vehicle_no_slip_point_ratio: float = 0.0,
        control_cyclist_no_slip_point_ratio: float = 0.0,
        control_vehicle_yaw_scale_rad: float = DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD,
        control_pedestrian_yaw_scale_rad: float = 0.20,
        control_cyclist_yaw_scale_rad: float = 0.06,
    ) -> None:
        self.commit_steps = int(commit_steps)
        self.pos_scale_m = float(pos_scale_m)
        self.control_pos_scale_m = float(control_pos_scale_m)
        (
            self.control_vehicle_no_slip_point_ratio,
            self.control_cyclist_no_slip_point_ratio,
        ) = validate_control_no_slip_ratio_config(
            vehicle_no_slip_point_ratio=control_vehicle_no_slip_point_ratio,
            cyclist_no_slip_point_ratio=control_cyclist_no_slip_point_ratio,
        )
        self.control_vehicle_yaw_scale_rad = control_vehicle_yaw_scale_rad
        self.control_pedestrian_yaw_scale_rad = control_pedestrian_yaw_scale_rad
        self.control_cyclist_yaw_scale_rad = control_cyclist_yaw_scale_rad
        (
            self.control_vehicle_yaw_scale_rad,
            self.control_pedestrian_yaw_scale_rad,
            self.control_cyclist_yaw_scale_rad,
        ) = validate_control_yaw_scale_config(
            vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
            pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
            cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
        )

    def commit(
        self,
        y_hat_norm: torch.Tensor,
        current_pos: torch.Tensor,
        current_head: torch.Tensor,
        agent_type: torch.Tensor | None = None,
        agent_length: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y_hat_norm = self._flow_output_to_pose_norm(
            y_hat_norm=y_hat_norm,
            agent_type=agent_type,
            agent_length=agent_length,
        )
        first_chunk = y_hat_norm[:, : self.commit_steps].clone()
        first_chunk[..., :2] = first_chunk[..., :2] * self.pos_scale_m

        delta_head = safe_angle_from_2d_vector(first_chunk[..., 2:4])

        commit_pos, _ = transform_to_global(
            pos_local=first_chunk[..., :2],
            head_local=None,
            pos_now=current_pos,
            head_now=current_head,
        )
        commit_head = wrap_angle(current_head.unsqueeze(1) + delta_head)

        next_pos = commit_pos[:, -1]
        next_head = commit_head[:, -1]
        return commit_pos, commit_head, next_pos, next_head

    def _flow_output_to_pose_norm(
        self,
        y_hat_norm: torch.Tensor,
        agent_type: torch.Tensor | None = None,
        agent_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Closed-loop commit paths consume the common pose-space flow view."""
        if agent_type is None:
            raise ValueError("agent_type is required for control-space flow.")
        return control_norm_to_pose_norm(
            control_norm=y_hat_norm,
            agent_type=agent_type,
            agent_length=agent_length,
            pos_scale_m=self.control_pos_scale_m,
            vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
            pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
            cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
            vehicle_no_slip_point_ratio=self.control_vehicle_no_slip_point_ratio,
            cyclist_no_slip_point_ratio=self.control_cyclist_no_slip_point_ratio,
        )

    def _build_full_future_from_flow(
        self,
        y_hat_norm: torch.Tensor,
        current_pos: torch.Tensor,
        current_head: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert the entire normalized 2s future into global centers and headings.

        Args:
            y_hat_norm: Normalized 2s future. Shape is ``[n_agent, 20, 4]``.
            current_pos: Current center. Shape is ``[n_agent, 2]``.
            current_head: Current heading. Shape is ``[n_agent]``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - future_pos: Global 2s future centers ``[n_agent, 20, 2]``
                - future_head: Global 2s future headings ``[n_agent, 20]``
        """
        future_local_xy = y_hat_norm[..., :2] * 20.0
        future_pos, _ = transform_to_global(
            pos_local=future_local_xy,
            head_local=None,
            pos_now=current_pos,
            head_now=current_head,
        )
        future_head = wrap_angle(
            current_head.unsqueeze(1) + safe_angle_from_2d_vector(y_hat_norm[..., 2:4])
        )
        return future_pos, future_head
