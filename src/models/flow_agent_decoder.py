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
#
# The algorithm implemented here also derives from SMART
# (https://github.com/rainmaker22/SMART/tree/0a312f3dca404b97d9e6a84a26839da9bed88956),
# Copyright SMART authors, Apache License 2.0 (licenses/SMART_LICENSE).

from __future__ import annotations

from typing import Dict, NamedTuple

import torch
from omegaconf import DictConfig

from src.layers.fourier import FourierEmbedding
from src.models.agent_encoder import SMARTAgentEncoder
from src.models.flow_local_decoder import (
    ContinuousCommitBridge,
    FlowODE,
    HierarchicalFlowDecoder,
)
from src.controls.kinematics import (
    CONTROL_FLOW_DIM,
    DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD,
    POSE_FLOW_DIM,
    control_norm_to_pose_norm,
    validate_control_no_slip_ratio_config,
    validate_control_yaw_scale_config,
)
from src.controls.traffic_lights import build_constant_light_time_delta_norm
from src.common.flow_horizon import validate_flow_window_steps
from src.common.rollout import transform_to_global

TensorDict = Dict[str, torch.Tensor]

# How many coarse steps of history the closed-loop rollout keeps attending over.
MAX_ROLLOUT_CONTEXT_STEPS = 14


class RolloutStepCounts(NamedTuple):
    """Length bookkeeping for one closed-loop rollout.

    ``future_*`` is how far the rollout runs and ``current_*`` the index of the
    last observed step. ``_10hz`` counts raw steps, ``_2hz`` coarse blocks of
    ``shift`` raw steps each.
    """

    future_10hz: int
    future_2hz: int
    current_10hz: int
    current_2hz: int


class ContextEdges(NamedTuple):
    """Edge index and edge embedding of each relation a context window is attended over."""

    temporal: tuple[torch.Tensor, torch.Tensor]
    map2agent: tuple[torch.Tensor, torch.Tensor]
    agent2agent: tuple[torch.Tensor, torch.Tensor]


def _heading_to_vector(heading: torch.Tensor) -> torch.Tensor:
    """Unit direction of each heading angle, added as a trailing axis of size 2."""
    return torch.stack([heading.cos(), heading.sin()], dim=-1)


def _rows_by_step(hidden: torch.Tensor, n_agent: int, n_step: int) -> torch.Tensor:
    """Reorder agent-major rows ``[n_agent * n_step, D]`` into step-major rows ``[n_step * n_agent, D]``."""
    return hidden.view(n_agent, n_step, -1).transpose(0, 1).reshape(n_step * n_agent, -1)


def _rows_by_agent(hidden: torch.Tensor, n_agent: int, n_step: int) -> torch.Tensor:
    """Fold step-major rows ``[n_step * n_agent, D]`` back into ``[n_agent, n_step, D]``."""
    return hidden.view(n_step, n_agent, -1).transpose(0, 1)


def _only_last_step(mask: torch.Tensor) -> torch.Tensor:
    """A copy of ``mask`` with every step except the newest switched off."""
    newest_only = torch.zeros_like(mask)
    newest_only[:, -1] = mask[:, -1]
    return newest_only


def _append_step(history: torch.Tensor, newest: torch.Tensor) -> torch.Tensor:
    """Append one step ``[n_agent, ...]`` to a per-step history ``[n_agent, n_step, ...]``."""
    return torch.cat([history, newest.unsqueeze(1)], dim=1)


def _map_side_inputs(map_feature: TensorDict) -> Dict[str, torch.Tensor | None]:
    """The map-side keyword arguments of ``build_map2agent_edge``."""
    return {
        "pos_pl": map_feature["position"],
        "orient_pl": map_feature["orientation"],
        "batch_pl": map_feature["batch"],
        "light_type": map_feature.get("light_type"),
    }


def _newest_step(
    pos_window: torch.Tensor,
    head_window: torch.Tensor,
    head_vector_window: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """The newest step of each window tensor, kept as a one-step window ``[n_agent, 1, ...]``."""
    return dict(
        pos_a=pos_window[:, -1:],
        head_a=head_window[:, -1:],
        head_vector_a=head_vector_window[:, -1:],
        mask=mask[:, -1:],
    )


class SMARTFlowAgentDecoder(SMARTAgentEncoder):

    def __init__(
        self,
        hidden_dim: int,
        num_historical_steps: int,
        num_future_steps: int,
        flow_window_steps: int,
        time_span: int | None,
        hist_drop_prob: float,
        pl2a_radius: float,
        a2a_radius: float,
        num_freq_bands: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dropout: float,
        flow_dim: int,
        flow_num_chunk_heads: int,
        flow_num_chunk_layers: int,
        sample_steps: int = 16,
        control_pos_scale_m: float = 1.0,
        control_vehicle_yaw_scale_rad: float = DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD,
        control_pedestrian_yaw_scale_rad: float = 0.20,
        control_cyclist_yaw_scale_rad: float = 0.06,
        control_vehicle_no_slip_point_ratio: float = 0.0,
        control_cyclist_no_slip_point_ratio: float = 0.0,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
            num_historical_steps=num_historical_steps,
            num_future_steps=num_future_steps,
            time_span=time_span,
            hist_drop_prob=hist_drop_prob,
            num_freq_bands=num_freq_bands,
            pl2a_radius=pl2a_radius,
            a2a_radius=a2a_radius,
        )
        self.flow_window_steps = validate_flow_window_steps(
            flow_window_steps=flow_window_steps,
            commit_steps=self.shift,
            num_future_steps=num_future_steps,
        )
        self.sample_steps = int(sample_steps)
        if self.sample_steps <= 0:
            raise ValueError(f"sample_steps must be positive, got {self.sample_steps}.")
        self.control_pos_scale_m = float(control_pos_scale_m)
        self.control_vehicle_yaw_scale_rad = control_vehicle_yaw_scale_rad
        self.control_pedestrian_yaw_scale_rad = control_pedestrian_yaw_scale_rad
        self.control_cyclist_yaw_scale_rad = control_cyclist_yaw_scale_rad
        (
            self.control_vehicle_no_slip_point_ratio,
            self.control_cyclist_no_slip_point_ratio,
        ) = validate_control_no_slip_ratio_config(
            vehicle_no_slip_point_ratio=control_vehicle_no_slip_point_ratio,
            cyclist_no_slip_point_ratio=control_cyclist_no_slip_point_ratio,
        )
        (
            self.control_vehicle_yaw_scale_rad,
            self.control_pedestrian_yaw_scale_rad,
            self.control_cyclist_yaw_scale_rad,
        ) = validate_control_yaw_scale_config(
            vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
            pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
            cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
        )
        self.flow_state_dim = CONTROL_FLOW_DIM
        # Created a second time on purpose. The parent already registers this
        # module; repeating it here is part of the initialisation sequence that
        # existing checkpoints were produced with, so it stays.
        self.r_a2a_emb = FourierEmbedding(
            input_dim=3,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.flow_decoder = HierarchicalFlowDecoder(
            context_dim=hidden_dim,
            flow_dim=flow_dim,
            num_future_steps=self.flow_window_steps,
            num_chunk_heads=flow_num_chunk_heads,
            num_chunk_layers=flow_num_chunk_layers,
            chunk_size=self.shift,
            flow_state_dim=self.flow_state_dim,
        )
        self.flow_ode = FlowODE()
        self.commit_bridge = ContinuousCommitBridge(
            commit_steps=self.shift,
            control_pos_scale_m=self.control_pos_scale_m,
            control_vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
            control_pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
            control_cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
            control_vehicle_no_slip_point_ratio=self.control_vehicle_no_slip_point_ratio,
            control_cyclist_no_slip_point_ratio=self.control_cyclist_no_slip_point_ratio,
        )

    def _run_attention_layer(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        r: torch.Tensor | None,
        edge_index: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        del layer_idx
        return layer(x, r, edge_index)

    def _build_step_offset_batch(
        self,
        batch: torch.Tensor,
        num_steps: int,
        num_graphs: int,
    ) -> torch.Tensor:
        """Offsets batch indices so agent nodes on different time axes do not mix.

        Args:
            batch: Scene indices. Shape ``[n_agent]``.
            num_steps: Number of coarse steps to unroll.
            num_graphs: Number of scenes in one batch.

        Returns:
            torch.Tensor:
                Batch indices shifted into a distinct range per step.
                Shape ``[num_steps * n_agent]``.
        """
        step_offsets = (
            torch.arange(num_steps, device=batch.device, dtype=batch.dtype)
            .repeat_interleave(batch.shape[0])
            * num_graphs
        )
        return batch.repeat(num_steps) + step_offsets

    def _build_initial_exec_state_pair(
        self,
        agent_features: TensorDict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepares the 2 most recent fine execution states for the first closed-loop block.

        Uses the explicit real 10Hz pair when available; otherwise falls back
        to the last two states of the current coarse window.

        Args:
            agent_features: Agent-feature dict for evaluation.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - exec_pos_pair: 2 most recent fine center points.
                  Shape ``[n_agent, 2, 2]``.
                - exec_head_pair: 2 most recent fine headings.
                  Shape ``[n_agent, 2]``.
                - exec_valid_pair: Validity of the recent fine states.
                  Shape ``[n_agent, 2]``.
        """
        if all(
            key in agent_features
            for key in [
                "rollout_init_fine_pos_pair",
                "rollout_init_fine_head_pair",
                "rollout_init_fine_valid_pair",
            ]
        ):
            return (
                agent_features["rollout_init_fine_pos_pair"].clone(),
                agent_features["rollout_init_fine_head_pair"].clone(),
                agent_features["rollout_init_fine_valid_pair"].clone(),
            )

        coarse_pos = agent_features["gt_pos"]
        coarse_head = agent_features["gt_heading"]
        coarse_valid = agent_features["valid_mask"]
        if coarse_pos.shape[1] >= 2:
            return (
                coarse_pos[:, -2:].clone(),
                coarse_head[:, -2:].clone(),
                coarse_valid[:, -2:].clone(),
            )

        exec_pos_pair = torch.cat([coarse_pos[:, -1:], coarse_pos[:, -1:]], dim=1)
        exec_head_pair = torch.cat([coarse_head[:, -1:], coarse_head[:, -1:]], dim=1)
        exec_valid_pair = torch.cat([coarse_valid[:, -1:], coarse_valid[:, -1:]], dim=1)
        return exec_pos_pair, exec_head_pair, exec_valid_pair

    def _pack_anchor_hidden(
        self,
        anchor_hidden: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Packs only valid anchor hiddens, in anchor order.

        Args:
            anchor_hidden: Context encoder output.
                Shape ``[n_agent, n_anchor, hidden_dim]``.
            anchor_mask: Validity of each anchor. Shape ``[n_agent, n_anchor]``.

        Returns:
            torch.Tensor:
                Hidden states gathered from valid anchors only.
                Shape ``[n_valid_anchor, hidden_dim]``.
        """
        packed_hidden = [
            anchor_hidden[:, anchor_idx][anchor_mask[:, anchor_idx]]
            for anchor_idx in range(anchor_hidden.shape[1])
            if anchor_mask[:, anchor_idx].any()
        ]
        if len(packed_hidden) == 0:
            return anchor_hidden.new_zeros((0, anchor_hidden.shape[-1]))
        return torch.cat(packed_hidden, dim=0)

    def build_anchor_context(
        self,
        agent_features: TensorDict,
        map_feature: TensorDict,
        anchor_mask: torch.Tensor,
        flow_clean_norm: torch.Tensor,
        flow_agent_type: torch.Tensor | None = None,
        flow_agent_length: torch.Tensor | None = None,
        flow_loss_mask: torch.Tensor | None = None,
        flow_clean_metric_norm: torch.Tensor | None = None,
    ) -> TensorDict:
        """Computes only the context hidden needed for open-loop anchor sampling."""
        if flow_clean_metric_norm is not None:
            expected_metric_shape = tuple(flow_clean_norm.shape[:2]) + (POSE_FLOW_DIM,)
            if tuple(flow_clean_metric_norm.shape) != expected_metric_shape:
                raise ValueError(
                    "flow_clean_metric_norm must be raw pose-space target with shape "
                    f"{expected_metric_shape}, got {tuple(flow_clean_metric_norm.shape)}."
                )
            flow_clean_metric_norm = flow_clean_metric_norm.to(
                device=flow_clean_norm.device,
                dtype=flow_clean_norm.dtype,
            )

        ctx_hidden_pack = self._encode_context(
            pos_a=agent_features["ctx_sampled_pos"],
            head_a=agent_features["ctx_sampled_heading"],
            mask=agent_features["ctx_valid"],
            agent_features=agent_features,
            map_feature=map_feature,
        )
        num_anchor = int(anchor_mask.shape[1])
        required_context_steps = num_anchor + 1
        if ctx_hidden_pack.shape[1] < required_context_steps:
            raise ValueError(
                "Flow anchor context requires one leading token plus all anchor tokens: "
                f"required={required_context_steps}, actual={ctx_hidden_pack.shape[1]}."
            )
        anchor_hidden = ctx_hidden_pack[:, 1:required_context_steps, :]
        output = {
            "flow_clean_norm": flow_clean_norm,
            "ctx_hidden_pack": ctx_hidden_pack,
            "anchor_hidden": anchor_hidden,
            "anchor_mask": anchor_mask,
        }
        if flow_agent_type is not None:
            output["flow_metric_agent_type"] = flow_agent_type
        if flow_agent_length is not None:
            output["flow_metric_agent_length"] = flow_agent_length
        if flow_loss_mask is not None:
            output["flow_loss_mask"] = flow_loss_mask
        if flow_clean_metric_norm is not None:
            output["flow_clean_metric_norm"] = flow_clean_metric_norm
        return output

    def _to_pose_metric_norm(
        self,
        value: torch.Tensor,
        agent_type: torch.Tensor | None,
        agent_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if value.shape[-1] != CONTROL_FLOW_DIM:
            return value
        if agent_type is None:
            raise ValueError(
                "agent_type is required to convert control-space flow output "
                "to pose-space metric representation."
            )
        return control_norm_to_pose_norm(
            control_norm=value,
            agent_type=agent_type.to(device=value.device),
            agent_length=(
                agent_length.to(device=value.device, dtype=value.dtype)
                if agent_length is not None
                else None
            ),
            pos_scale_m=self.control_pos_scale_m,
            vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
            pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
            cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
            vehicle_no_slip_point_ratio=getattr(self, "control_vehicle_no_slip_point_ratio", 0.0),
            cyclist_no_slip_point_ratio=getattr(self, "control_cyclist_no_slip_point_ratio", 0.0),
        )

    def flow_norm_to_pose_metric_norm(
        self,
        value: torch.Tensor,
        agent_type: torch.Tensor | None,
        agent_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Converts to the pose-space flow representation used by the metric/visualization path."""
        return self._to_pose_metric_norm(
            value=value,
            agent_type=agent_type,
            agent_length=agent_length,
        )


    def _sample_open_loop_future_from_hidden(
        self,
        anchor_hidden_valid: torch.Tensor,
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        backprop_last_k: int | None = None,
    ) -> torch.Tensor:
        """Generates the 2s future via the real generation path from valid anchor context only.

        Args:
            anchor_hidden_valid: Context gathered from valid anchors only.
                Shape ``[n_valid_anchor, hidden_dim]``.
            sampling_scheme: Sampling step count, method, and noise scale settings.
            sampling_seed: Seed to reproduce the same initial noise for each validation.
            backprop_last_k: How many final steps to backpropagate through.
                ``None`` backpropagates through all steps.

        Returns:
            torch.Tensor: Generated normalized 2s future.
                Shape ``[n_valid_anchor, 20, 4]``.
        """
        if anchor_hidden_valid.numel() == 0:
            return anchor_hidden_valid.new_zeros((0, self.flow_window_steps, self.flow_state_dim))

        generator = None
        if sampling_seed is not None:
            generator = torch.Generator(device=anchor_hidden_valid.device)
            generator.manual_seed(int(sampling_seed))

        x_init_norm = torch.randn(
            anchor_hidden_valid.shape[0],
            self.flow_window_steps,
            self.flow_state_dim,
            device=anchor_hidden_valid.device,
            dtype=anchor_hidden_valid.dtype,
            generator=generator,
        ) * getattr(sampling_scheme, "noise_scale", 1.0)
        if backprop_last_k is None:
            backprop_last_k = getattr(sampling_scheme, "backprop_last_k", None)

        return self.flow_ode.generate(
            x_init=x_init_norm,
            model_fn=lambda x_t, tau: self.flow_decoder(anchor_hidden_valid, x_t, tau),
            steps=self.sample_steps,
            backprop_last_k=backprop_last_k,
        )

    def sample_open_loop_future(
        self,
        anchor_hidden: torch.Tensor,
        anchor_mask: torch.Tensor,
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        backprop_last_k: int | None = None,
    ) -> torch.Tensor:
        """Selects valid anchors from all anchor contexts and runs the real generation path.

        Args:
            anchor_hidden: All anchor contexts.
                Shape ``[n_agent, n_anchor, hidden_dim]``.
            anchor_mask: Which anchors to actually evaluate.
                Shape ``[n_agent, n_anchor]``.
            sampling_scheme: Sampling step count, method, and noise scale settings.
            sampling_seed: Seed to reproduce the same initial noise for each validation.
            backprop_last_k: How many final steps to backpropagate through.
                ``None`` backpropagates through all steps.

        Returns:
            torch.Tensor: Generated normalized 2s future.
                Shape ``[n_valid_anchor, 20, 4]``.
        """
        anchor_hidden_valid = self._pack_anchor_hidden(anchor_hidden, anchor_mask)
        return self._sample_open_loop_future_from_hidden(
            anchor_hidden_valid=anchor_hidden_valid,
            sampling_scheme=sampling_scheme,
            sampling_seed=sampling_seed,
            backprop_last_k=backprop_last_k,
        )


    def _build_rollout_noise_tape(
        self,
        num_agent: int,
        tape_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        scenario_sampling_seeds: torch.Tensor | None = None,
        scenario_sampling_signs: torch.Tensor | None = None,
        agent_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Builds, once, the long noise tape reused across the whole closed-loop rollout.

        Args:
            num_agent: Total number of agents in the current batch.
            tape_steps: Time length of the long noise tape.
            device: Device on which to build the noise tape.
            dtype: Noise tape dtype.
            sampling_scheme: Sampling step count, method, and noise scale settings.
            sampling_seed: Seed used when the whole batch shares a single seed.
            scenario_sampling_seeds: Fixed per-scenario seeds.
                Shape ``[n_scenario]``.
            scenario_sampling_signs: Per-scenario noise signs.
                Shape ``[n_scenario]``. ``None`` means all ``+1``.
            agent_batch: Which scenario each agent belongs to.
                Shape ``[n_agent]``.

        Returns:
            torch.Tensor:
                Long Gaussian noise each agent shares across the whole rollout.
                Shape ``[n_agent, tape_steps, flow_state_dim]``.
        """
        noise_scale = float(getattr(sampling_scheme, "noise_scale", 1.0))
        if num_agent == 0:
            return torch.zeros((0, tape_steps, self.flow_state_dim), device=device, dtype=dtype)

        if scenario_sampling_seeds is not None:
            if agent_batch is None:
                raise ValueError("agent_batch is required to build per-scenario noise tapes.")
            if tuple(agent_batch.shape) != (num_agent,):
                raise ValueError(
                    "agent_batch must have one entry per agent, "
                    f"got {tuple(agent_batch.shape)} for num_agent={num_agent}."
                )
            agent_batch = agent_batch.to(device=device, dtype=torch.long)
            if int(agent_batch.min().item()) < 0:
                raise ValueError("agent_batch must be non-negative.")
            if int(agent_batch.max().item()) >= int(scenario_sampling_seeds.shape[0]):
                raise ValueError(
                    "agent_batch contains an index outside scenario_sampling_seeds, "
                    f"max={int(agent_batch.max().item())}, "
                    f"n_scenario={int(scenario_sampling_seeds.shape[0])}."
                )
            if (
                scenario_sampling_signs is not None
                and scenario_sampling_signs.shape != scenario_sampling_seeds.shape
            ):
                raise ValueError(
                    "scenario_sampling_signs must match scenario_sampling_seeds shape, "
                    f"got {tuple(scenario_sampling_signs.shape)} and "
                    f"{tuple(scenario_sampling_seeds.shape)}."
                )
            noise_tape = torch.empty(
                (num_agent, tape_steps, self.flow_state_dim),
                device=device,
                dtype=dtype,
            )
            scenario_seed_list = scenario_sampling_seeds.detach().cpu().tolist()
            scenario_sign_list = (
                scenario_sampling_signs.detach().cpu().tolist()
                if scenario_sampling_signs is not None
                else None
            )
            for scenario_idx, scenario_seed_value in enumerate(scenario_seed_list):
                scenario_mask = agent_batch == scenario_idx
                if not bool(scenario_mask.any()):
                    continue
                scenario_sign = (
                    float(scenario_sign_list[scenario_idx])
                    if scenario_sign_list is not None
                    else 1.0
                )
                generator = torch.Generator(device=device)
                generator.manual_seed(int(scenario_seed_value))
                num_scenario_agents = int(scenario_mask.sum().item())
                scenario_noise = torch.randn(
                    num_scenario_agents,
                    tape_steps,
                    self.flow_state_dim,
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
                noise_tape[scenario_mask] = scenario_noise * scenario_sign
            return self._apply_rollout_noise_scale(
                noise_tape=noise_tape,
                noise_scale=noise_scale,
            )

        generator = None
        if sampling_seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(sampling_seed))
        noise_tape = torch.randn(
            num_agent,
            tape_steps,
            self.flow_state_dim,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        return self._apply_rollout_noise_scale(
            noise_tape=noise_tape,
            noise_scale=noise_scale,
        )

    def _apply_rollout_noise_scale(
        self,
        noise_tape: torch.Tensor,
        noise_scale: float,
    ) -> torch.Tensor:
        """Apply scalar closed-loop noise scale."""
        return noise_tape * float(noise_scale)

    def _build_context_edges(
        self,
        pos_a: torch.Tensor,
        head_a: torch.Tensor,
        head_vector_a: torch.Tensor,
        mask: torch.Tensor,
        agent_features: TensorDict,
        map_feature: TensorDict,
    ) -> ContextEdges:
        """Connects every (agent, step) node of a window along time, to the map and to its neighbours.

        All window tensors are ``[n_agent, n_step, ...]``. Agent-to-agent edges
        get a scene index shifted per step so an agent only meets neighbours
        from the same step, while map edges use the plain scene index.
        """
        n_step = pos_a.shape[1]
        scene = agent_features["batch"]
        nodes = dict(pos_a=pos_a, head_a=head_a, head_vector_a=head_vector_a, mask=mask)
        temporal = self.build_temporal_edge(**nodes)
        agent2agent = self.build_interaction_edge(
            **nodes,
            batch_s=self._build_step_offset_batch(
                batch=scene,
                num_steps=n_step,
                num_graphs=agent_features["num_graphs"],
            ),
        )
        map2agent = self.build_map2agent_edge(
            **nodes,
            batch_s=scene.repeat(n_step),
            **_map_side_inputs(map_feature),
        )
        return ContextEdges(temporal=temporal, map2agent=map2agent, agent2agent=agent2agent)

    def _attend_window(
        self,
        layer_idx: int,
        feat_a: torch.Tensor,
        feat_map: torch.Tensor,
        edges: ContextEdges,
        n_agent: int,
        n_step: int,
    ) -> torch.Tensor:
        """One layer of temporal, map-to-agent and agent-to-agent attention over a whole window.

        ``feat_a`` is ``[n_agent, n_step, hidden_dim]`` and so is the result. In
        between, rows are laid out step-major because the map and interaction
        edges index nodes that way.
        """
        (edge_index_t, r_t), (edge_index_pl2a, r_pl2a), (edge_index_a2a, r_a2a) = edges
        hidden = self._run_attention_layer(
            self.t_attn_layers[layer_idx],
            feat_a.flatten(0, 1),
            r_t,
            edge_index_t,
            layer_idx=layer_idx,
        )
        hidden = _rows_by_step(hidden, n_agent, n_step)
        hidden = self._run_attention_layer(
            self.pt2a_attn_layers[layer_idx],
            (feat_map, hidden),
            r_pl2a,
            edge_index_pl2a,
            layer_idx=layer_idx,
        )
        hidden = self._run_attention_layer(
            self.a2a_attn_layers[layer_idx],
            hidden,
            r_a2a,
            edge_index_a2a,
            layer_idx=layer_idx,
        )
        return _rows_by_agent(hidden, n_agent, n_step)

    def _encode_context(
        self,
        pos_a: torch.Tensor,
        head_a: torch.Tensor,
        mask: torch.Tensor,
        agent_features: TensorDict,
        map_feature: TensorDict,
    ) -> torch.Tensor:
        """Attends over one context window and returns a hidden state per (agent, step).

        ``pos_a``, ``head_a`` and ``mask`` are the sampled context poses,
        ``[n_agent, n_step, ...]``; the fine 10 Hz history behind each coarse
        step comes from ``agent_features``. Returns ``[n_agent, n_step, hidden_dim]``.
        """
        n_agent, n_step = head_a.shape
        head_vector_a = _heading_to_vector(head_a)
        feat_a = self.agent_history_embedding(
            pos_a=pos_a,
            head_vector_a=head_vector_a,
            agent_type=agent_features["type"],
            agent_shape=agent_features["shape"],
            valid_mask=mask,
            fine_pos_a=agent_features["ctx_fine_pos"],
            fine_head_a=agent_features["ctx_fine_heading"],
            fine_valid_mask=agent_features["ctx_fine_valid"],
            fine_base_pos_a=agent_features["ctx_fine_base_pos"],
            fine_base_head_a=agent_features["ctx_fine_base_heading"],
        )
        edges = self._build_context_edges(
            pos_a=pos_a,
            head_a=head_a,
            head_vector_a=head_vector_a,
            mask=mask,
            agent_features=agent_features,
            map_feature=map_feature,
        )
        feat_map = map_feature["pt_token"]
        for layer_idx in range(self.num_layers):
            feat_a = self._attend_window(layer_idx, feat_a, feat_map, edges, n_agent, n_step)
        return feat_a

    def forward(
        self,
        agent_features: TensorDict,
        map_feature: TensorDict,
        anchor_mask: torch.Tensor,
        flow_clean_norm: torch.Tensor,
        flow_agent_type: torch.Tensor | None = None,
        flow_agent_length: torch.Tensor | None = None,
        flow_loss_mask: torch.Tensor | None = None,
        flow_clean_metric_norm: torch.Tensor | None = None,
    ) -> TensorDict:
        """Selects anchors for training or evaluation and produces flow decoder outputs.

        Args:
            agent_features: Agent-state feature dict.
            map_feature: Map feature dict produced by the map encoder.
            anchor_mask: Anchors to use. Shape ``[n_agent, n_anchor]``.
            flow_clean_norm: Ground-truth future.
                Shape ``[n_valid_anchor, flow_window_steps, 4]``.
            flow_loss_mask: Future steps to include in the loss.
                Shape ``[n_valid_anchor, flow_window_steps]``.
                If absent, all steps are used.
            flow_clean_metric_norm: Raw GT pose-space representation used as ground
                truth by open-loop metric/visualization. In control-space training
                it is separated from the clean control target.

        Returns:
            TensorDict:
                Dict with flow prediction, target, anchor context, current
                position/heading, and batch info.
        """
        if flow_loss_mask is not None:
            expected_shape = tuple(flow_clean_norm.shape[:2])
            if tuple(flow_loss_mask.shape) != expected_shape:
                raise ValueError(
                    "flow_loss_mask shape must match flow_clean_norm first two dimensions: "
                    f"expected={expected_shape}, actual={tuple(flow_loss_mask.shape)}."
                )
            flow_loss_mask = flow_loss_mask.to(device=flow_clean_norm.device, dtype=torch.bool)
        if flow_clean_metric_norm is not None:
            expected_metric_shape = tuple(flow_clean_norm.shape[:2]) + (POSE_FLOW_DIM,)
            if tuple(flow_clean_metric_norm.shape) != expected_metric_shape:
                raise ValueError(
                    "flow_clean_metric_norm must be raw pose-space target with shape "
                    f"{expected_metric_shape}, got {tuple(flow_clean_metric_norm.shape)}."
                )
            flow_clean_metric_norm = flow_clean_metric_norm.to(
                device=flow_clean_norm.device,
                dtype=flow_clean_norm.dtype,
            )

        anchor_context = self.build_anchor_context(
            agent_features=agent_features,
            map_feature=map_feature,
            anchor_mask=anchor_mask,
            flow_clean_norm=flow_clean_norm,
            flow_agent_type=flow_agent_type,
            flow_agent_length=flow_agent_length,
            flow_loss_mask=flow_loss_mask,
            flow_clean_metric_norm=flow_clean_metric_norm,
        )
        ctx_hidden_pack = anchor_context["ctx_hidden_pack"]
        anchor_hidden = anchor_context["anchor_hidden"]
        anchor_hidden_valid = self._pack_anchor_hidden(anchor_hidden, anchor_mask)

        if flow_clean_norm.numel() == 0:
            empty = flow_clean_norm.new_zeros((0, self.flow_window_steps, self.flow_state_dim))
            output = {
                "flow_pred_norm": empty,
                "flow_target_norm": empty,
                "flow_pred_clean_norm": empty,
                "flow_clean_norm": empty,
                "ctx_hidden_pack": ctx_hidden_pack,
                "anchor_hidden": anchor_hidden,
                "anchor_mask": anchor_mask,
            }
            if flow_agent_type is not None:
                output["flow_metric_agent_type"] = flow_agent_type
                if flow_agent_length is not None:
                    output["flow_metric_agent_length"] = flow_agent_length
                output["flow_pred_clean_metric_norm"] = self._to_pose_metric_norm(
                    empty,
                    flow_agent_type,
                    flow_agent_length,
                )
                output["flow_clean_metric_norm"] = (
                    flow_clean_metric_norm
                    if flow_clean_metric_norm is not None
                    else self._to_pose_metric_norm(empty, flow_agent_type, flow_agent_length)
                )
            elif flow_clean_metric_norm is not None:
                output["flow_clean_metric_norm"] = flow_clean_metric_norm
            if flow_loss_mask is not None:
                output["flow_loss_mask"] = flow_loss_mask
            return output

        flow_sample = self.flow_ode.sample(flow_clean_norm, target_type="velocity")
        flow_pred_norm = self.flow_decoder(
            anchor_hidden_valid,
            flow_sample.x_t,
            flow_sample.tau,
            future_valid_mask=flow_loss_mask,
        )
        if bool(getattr(self, "training", False)) and torch.is_grad_enabled():
            with torch.no_grad():
                flow_pred_clean_norm = self.flow_ode.predict_clean_from_velocity(
                    flow_sample.x_t.detach(),
                    flow_pred_norm.detach(),
                    flow_sample.tau.detach(),
                )
        else:
            flow_pred_clean_norm = self.flow_ode.predict_clean_from_velocity(
                flow_sample.x_t,
                flow_pred_norm,
                flow_sample.tau,
            )
        output = {
            "flow_pred_norm": flow_pred_norm,
            "flow_target_norm": flow_sample.target,
            "flow_pred_clean_norm": flow_pred_clean_norm,
            "flow_clean_norm": flow_clean_norm,
            "ctx_hidden_pack": ctx_hidden_pack,
            "anchor_hidden": anchor_hidden,
            "anchor_mask": anchor_mask,
        }
        if flow_agent_type is not None:
            output["flow_metric_agent_type"] = flow_agent_type
            if flow_agent_length is not None:
                output["flow_metric_agent_length"] = flow_agent_length
            output["flow_pred_clean_metric_norm"] = self._to_pose_metric_norm(
                flow_pred_clean_norm,
                flow_agent_type,
                flow_agent_length,
            )
            output["flow_clean_metric_norm"] = (
                flow_clean_metric_norm
                if flow_clean_metric_norm is not None
                else self._to_pose_metric_norm(
                    flow_clean_norm,
                    flow_agent_type,
                    flow_agent_length,
                )
            )
        elif flow_clean_metric_norm is not None:
            output["flow_clean_metric_norm"] = flow_clean_metric_norm
        if flow_loss_mask is not None:
            output["flow_loss_mask"] = flow_loss_mask
        return output

    def _rollout_step_counts(self) -> RolloutStepCounts:
        """Rollout length and the index of the last observed step, in raw and coarse steps."""
        future_10hz = self.num_future_steps
        current_10hz = self.num_historical_steps - 1
        return RolloutStepCounts(
            future_10hz=future_10hz,
            future_2hz=future_10hz // self.shift,
            current_10hz=current_10hz,
            current_2hz=current_10hz // self.shift,
        )

    def _prepare_rollout_cache_impl(
        self,
        agent_features: TensorDict,
        map_feature: TensorDict,
    ) -> Dict[str, object]:
        """Builds, once, the initial context shared by multiple rollouts.

        Args:
            agent_features: Agent-feature dict for evaluation.
            map_feature: Map feature dict encoded once.

        Returns:
            Dict[str, object]:
                Cache holding the state right before the first rollout.
                Window state tensors have shape ``[n_agent, n_hist, ...]``, and
                per-layer temporal caches are stored as ``feat_a_t_dict[layer]``.
        """
        n_agent = agent_features["valid_mask"].shape[0]
        steps = self._rollout_step_counts()
        observed_steps = steps.current_2hz

        def observed(key: str) -> torch.Tensor:
            """The coarse steps seen so far, copied so the rollout may extend them freely."""
            return agent_features[key][:, :observed_steps].clone()

        pos_window = observed("gt_pos")
        head_window = observed("gt_heading")
        head_vector_window = _heading_to_vector(head_window)
        valid_window = observed("valid_mask")
        fine_pos_window = observed("ctx_fine_pos")
        fine_head_window = observed("ctx_fine_heading")
        fine_valid_window = observed("ctx_fine_valid")
        fine_base_pos_window = observed("ctx_fine_base_pos")
        fine_base_head_window = observed("ctx_fine_base_heading")
        exec_pos_pair_10hz, exec_head_pair_10hz, exec_valid_pair_10hz = (
            self._build_initial_exec_state_pair(agent_features=agent_features)
        )

        feat_a = self.agent_history_embedding(
            pos_a=pos_window,
            head_vector_a=head_vector_window,
            agent_type=agent_features["type"],
            agent_shape=agent_features["shape"],
            valid_mask=valid_window,
            fine_pos_a=fine_pos_window,
            fine_head_a=fine_head_window,
            fine_valid_mask=fine_valid_window,
            fine_base_pos_a=fine_base_pos_window,
            fine_base_head_a=fine_base_head_window,
        )

        n_step = pos_window.shape[1]
        (edge_index_t, r_t), (edge_index_pl2a, r_pl2a), (edge_index_a2a, r_a2a) = (
            self._build_context_edges(
                pos_a=pos_window,
                head_a=head_window,
                head_vector_a=head_vector_window,
                mask=valid_window,
                agent_features=agent_features,
                map_feature=map_feature,
            )
        )

        # Every layer attends over the whole window. Each layer's input is kept
        # so the rollout can later extend it one step at a time.
        feat_map = map_feature["pt_token"]
        feat_a_t_dict: Dict[int, torch.Tensor] = {}
        feat_a_now = feat_a[:, -1].clone()
        layer_input = feat_a
        for layer_idx in range(self.num_layers):
            hidden = self.t_attn_layers[layer_idx](layer_input.flatten(0, 1), r_t, edge_index_t)
            hidden = _rows_by_step(hidden, n_agent, n_step)
            hidden = self.pt2a_attn_layers[layer_idx]((feat_map, hidden), r_pl2a, edge_index_pl2a)
            hidden = self.a2a_attn_layers[layer_idx](hidden, r_a2a, edge_index_a2a)
            layer_input = _rows_by_agent(hidden, n_agent, n_step)
            feat_a_now = layer_input[:, -1]
            if layer_idx + 1 < self.num_layers:
                feat_a_t_dict[layer_idx + 1] = layer_input

        return {
            "n_agent": n_agent,
            "n_step_future_10hz": steps.future_10hz,
            "n_step_future_2hz": steps.future_2hz,
            "max_context_steps": MAX_ROLLOUT_CONTEXT_STEPS,
            "pos_window": pos_window,
            "head_window": head_window,
            "head_vector_window": head_vector_window,
            "valid_window": valid_window,
            "fine_pos_window": fine_pos_window,
            "fine_head_window": fine_head_window,
            "fine_valid_window": fine_valid_window,
            "fine_base_pos_window": fine_base_pos_window,
            "fine_base_head_window": fine_base_head_window,
            "exec_pos_pair_10hz": exec_pos_pair_10hz,
            "exec_head_pair_10hz": exec_head_pair_10hz,
            "exec_valid_pair_10hz": exec_valid_pair_10hz,
            "feat_a": feat_a,
            "feat_a_now": feat_a_now,
            "feat_a_t_dict": feat_a_t_dict,
        }

    @torch.no_grad()
    def prepare_inference_cache(
        self,
        agent_features: TensorDict,
        map_feature: TensorDict,
    ) -> Dict[str, object]:
        """Builds the no-gradient rollout cache used for evaluation and submission.

        Args:
            agent_features: Agent-feature dict for evaluation. Agent-axis shape is ``[n_agent, ...]``.
            map_feature: Map encoder output.

        Returns:
            Dict[str, object]: Initial state cache for the closed-loop rollout.
        """
        return self._prepare_rollout_cache_impl(
            agent_features=agent_features,
            map_feature=map_feature,
        )

    def prepare_training_rollout_cache(
        self,
        agent_features: TensorDict,
        map_feature: TensorDict,
    ) -> Dict[str, object]:
        """Builds the gradient-preserving rollout cache for self-forced training.

        Args:
            agent_features: Agent-feature dict in evaluation mode. Agent-axis shape is ``[n_agent, ...]``.
            map_feature: Map encoder output of the current Generator.

        Returns:
            Dict[str, object]: Initial cache for the N-second self-rollout.
        """
        return self._prepare_rollout_cache_impl(
            agent_features=agent_features,
            map_feature=map_feature,
        )

    def _clone_rollout_cache(self, rollout_cache: Dict[str, object]) -> Dict[str, object]:
        """Safely copies only the state that changes per rollout.

        Args:
            rollout_cache: Original cache built by ``prepare_inference_cache``.

        Returns:
            Dict[str, object]:
                Copy used only by the current rollout.
        """
        cloned_cache = dict(rollout_cache)
        for key in [
            "pos_window",
            "head_window",
            "head_vector_window",
            "valid_window",
            "fine_pos_window",
            "fine_head_window",
            "fine_valid_window",
            "fine_base_pos_window",
            "fine_base_head_window",
            "exec_pos_pair_10hz",
            "exec_head_pair_10hz",
            "exec_valid_pair_10hz",
            "feat_a",
            "feat_a_now",
        ]:
            value = rollout_cache[key]
            if torch.is_tensor(value):
                cloned_cache[key] = value.clone()
        feat_a_t_dict = rollout_cache["feat_a_t_dict"]
        if isinstance(feat_a_t_dict, dict):
            cloned_cache["feat_a_t_dict"] = {
                layer_idx: layer_value.clone()
                for layer_idx, layer_value in feat_a_t_dict.items()
            }
        return cloned_cache

    def _resolve_training_backprop_last_k(
        self,
        sampling_scheme: DictConfig,
    ) -> int | None:
        """Determines how many final denoising steps keep gradients during self-forced generation.

        Args:
            sampling_scheme: Self-forced rollout sampling config.

        Returns:
            int | None:
                Number of final denoising steps that keep gradients.
                ``None`` means all denoising steps keep gradients.
        """
        configured_last_k = getattr(sampling_scheme, "backprop_last_k", None)
        if configured_last_k is not None:
            backprop_last_k = int(configured_last_k)
            if backprop_last_k < 1:
                raise ValueError(
                    "sampling.backprop_last_k must be positive when set, "
                    f"got {backprop_last_k}."
                )
            return backprop_last_k
        return None

    def _rollout_from_cache_impl(
        self,
        rollout_cache: Dict[str, object],
        agent_features: TensorDict,
        map_feature: TensorDict,
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        scenario_sampling_seeds: torch.Tensor | None = None,
        scenario_sampling_signs: torch.Tensor | None = None,
        return_flow_2s_preview: bool = False,
        rollout_steps_2hz: int | None = None,
    ) -> TensorDict:
        """Copies the shared cache and performs a single closed-loop rollout.

        Args:
            rollout_cache: Original cache built by ``prepare_inference_cache``.
            agent_features: Agent-feature dict for evaluation.
            map_feature: Map feature dict encoded once.
            sampling_scheme: Sampling config.
            sampling_seed: Fixed random seed used when the whole batch shares a single seed.
            scenario_sampling_seeds: Fixed per-scenario seeds.
                Shape ``[n_scenario]``.
            scenario_sampling_signs: Per-scenario noise signs.
                Shape ``[n_scenario]``.
        Returns:
            TensorDict:
                Result of a single rollout. Has the same keys as the existing
                inference return. With ``return_flow_2s_preview=True``, also
                returns the raw per-step 2s preview.
        """
        state = self._clone_rollout_cache(rollout_cache)
        n_agent = int(state["n_agent"])
        total_step_future_2hz = int(state["n_step_future_2hz"])
        if rollout_steps_2hz is None:
            n_step_future_2hz = total_step_future_2hz
        else:
            n_step_future_2hz = int(rollout_steps_2hz)
            if n_step_future_2hz <= 0:
                raise ValueError("rollout_steps_2hz must be positive.")
            if n_step_future_2hz > total_step_future_2hz:
                raise ValueError(
                    "rollout_steps_2hz cannot exceed the full rollout length: "
                    f"got {n_step_future_2hz} and {total_step_future_2hz}."
                )
        n_step_future_10hz = n_step_future_2hz * self.shift
        max_context_steps = int(state["max_context_steps"])
        pos_window = state["pos_window"]
        head_window = state["head_window"]
        head_vector_window = state["head_vector_window"]
        valid_window = state["valid_window"]
        fine_pos_window = state["fine_pos_window"]
        fine_head_window = state["fine_head_window"]
        fine_valid_window = state["fine_valid_window"]
        fine_base_pos_window = state["fine_base_pos_window"]
        fine_base_head_window = state["fine_base_head_window"]
        exec_pos_pair_10hz = state["exec_pos_pair_10hz"]
        exec_head_pair_10hz = state["exec_head_pair_10hz"]
        exec_valid_pair_10hz = state["exec_valid_pair_10hz"]
        feat_a = state["feat_a"]
        feat_a_now = state["feat_a_now"]
        feat_a_t_dict = state["feat_a_t_dict"]

        coarse_pos_list = [pos_window[:, i].clone() for i in range(pos_window.shape[1])]
        coarse_head_list = [head_window[:, i].clone() for i in range(head_window.shape[1])]
        coarse_valid_list = [valid_window[:, i].clone() for i in range(valid_window.shape[1])]

        pred_traj_10hz = torch.zeros(
            (n_agent, n_step_future_10hz, 2),
            dtype=pos_window.dtype,
            device=pos_window.device,
        )
        pred_head_10hz = torch.zeros(
            (n_agent, n_step_future_10hz),
            dtype=head_window.dtype,
            device=head_window.device,
        )
        pred_flow_2s_traj = None
        pred_flow_2s_valid = None
        if return_flow_2s_preview:
            pred_flow_2s_traj = torch.zeros(
                (n_agent, n_step_future_2hz, self.flow_window_steps, 2),
                dtype=pos_window.dtype,
                device=pos_window.device,
            )
            pred_flow_2s_valid = torch.zeros(
                (n_agent, n_step_future_2hz),
                dtype=torch.bool,
                device=pos_window.device,
            )
        sample_window_steps = self.flow_window_steps
        rollout_noise_tape = self._build_rollout_noise_tape(
            num_agent=n_agent,
            tape_steps=n_step_future_10hz + sample_window_steps - self.shift,
            device=feat_a_now.device,
            dtype=feat_a_now.dtype,
            sampling_scheme=sampling_scheme,
            sampling_seed=sampling_seed,
            scenario_sampling_seeds=scenario_sampling_seeds,
            scenario_sampling_signs=scenario_sampling_signs,
            agent_batch=agent_features["batch"],
        )
        for t in range(n_step_future_2hz):
            n_step = pos_window.shape[1]
            if t == 0:
                current_hidden = feat_a_now
            else:
                # Only the newest step is queried; the earlier steps serve as keys.
                inference_mask = _only_last_step(valid_window)
                edge_index_t, r_t = self.build_temporal_edge(
                    pos_a=pos_window,
                    head_a=head_window,
                    head_vector_a=head_vector_window,
                    mask=valid_window,
                    inference_mask=inference_mask,
                )
                # r_t was built from the original edge_index_t, so keep it immutable for autograd.
                edge_index_t_current = torch.stack(
                    [
                        edge_index_t[0],
                        (edge_index_t[1] + 1) // n_step - 1,
                    ],
                    dim=0,
                )

                # Each builder gets its own one-step views, so their gradients reach
                # the window separately instead of merged through a shared slice.
                newest = (pos_window, head_window, head_vector_window, inference_mask)
                edge_index_pl2a, r_pl2a = self.build_map2agent_edge(
                    **_newest_step(*newest),
                    batch_s=agent_features["batch"],
                    **_map_side_inputs(map_feature),
                    light_time_delta_norm=build_constant_light_time_delta_norm(
                        num_agents=n_agent,
                        num_steps=1,
                        delta_seconds=float(t * self.shift) * 0.1,
                        device=pos_window.device,
                        dtype=pos_window.dtype,
                    ),
                )
                edge_index_a2a, r_a2a = self.build_interaction_edge(
                    **_newest_step(*newest),
                    batch_s=agent_features["batch"],
                )

                for layer_idx in range(self.num_layers):
                    layer_input = feat_a if layer_idx == 0 else feat_a_t_dict[layer_idx]
                    current_hidden = self.t_attn_layers[layer_idx](
                        (layer_input.flatten(0, 1), layer_input[:, -1]),
                        r_t,
                        edge_index_t_current,
                    )
                    current_hidden = self.pt2a_attn_layers[layer_idx](
                        (map_feature["pt_token"], current_hidden),
                        r_pl2a,
                        edge_index_pl2a,
                    )
                    current_hidden = self.a2a_attn_layers[layer_idx](
                        current_hidden, r_a2a, edge_index_a2a
                    )
                    if layer_idx + 1 < self.num_layers:
                        feat_a_t_dict[layer_idx + 1] = _append_step(
                            feat_a_t_dict[layer_idx + 1], current_hidden
                        )

            active_mask = valid_window[:, -1]
            next_pos = pos_window[:, -1].clone()
            next_head = head_window[:, -1].clone()
            commit_traj_step = pred_traj_10hz.new_zeros((n_agent, self.shift, 2))
            commit_head_step = pred_head_10hz.new_zeros((n_agent, self.shift))
            fine_pos_next = fine_pos_window.new_zeros((n_agent, self.shift, 2))
            fine_head_next = fine_head_window.new_zeros((n_agent, self.shift))
            fine_valid_next = fine_valid_window.new_zeros((n_agent, self.shift))
            fine_base_pos_next = fine_base_pos_window.new_zeros((n_agent, 2))
            fine_base_head_next = fine_base_head_window.new_zeros((n_agent,))

            if active_mask.any():
                active_hidden = current_hidden[active_mask]
                noise_start = t * self.shift
                x_init_norm = rollout_noise_tape[
                    active_mask,
                    noise_start : noise_start + sample_window_steps,
                ].contiguous()
                flow_sample_backprop_last_k = self._resolve_training_backprop_last_k(
                    sampling_scheme=sampling_scheme,
                )
                y_hat_norm = self.flow_ode.generate(
                    x_init=x_init_norm,
                    model_fn=lambda x_t, tau: self.flow_decoder(active_hidden, x_t, tau),
                    steps=self.sample_steps,
                    backprop_last_k=flow_sample_backprop_last_k,
                )
                current_pos_act = pos_window[active_mask, -1]
                current_head_act = head_window[active_mask, -1]
                active_agent_type = agent_features["type"][active_mask]
                active_agent_length = agent_features["shape"][active_mask, 0]
                if return_flow_2s_preview:
                    y_hat_metric_norm = self._to_pose_metric_norm(
                        y_hat_norm,
                        active_agent_type,
                        active_agent_length,
                    )
                    preview_pos_local = y_hat_metric_norm[..., :2] * 20.0
                    preview_pos_global, _ = transform_to_global(
                        pos_local=preview_pos_local,
                        head_local=None,
                        pos_now=current_pos_act,
                        head_now=current_head_act,
                    )
                    pred_flow_2s_traj[active_mask, t] = preview_pos_global
                    pred_flow_2s_valid[active_mask, t] = True
                (
                    raw_commit_pos_act,
                    raw_commit_head_act,
                    _,
                    _,
                ) = self.commit_bridge.commit(
                    y_hat_norm=y_hat_norm,
                    current_pos=current_pos_act,
                    current_head=current_head_act,
                    agent_type=active_agent_type,
                    agent_length=active_agent_length,
                )
                commit_pos_act = raw_commit_pos_act.clone()
                commit_head_act = raw_commit_head_act.clone()
                next_pos_act = commit_pos_act[:, -1].clone()
                next_head_act = commit_head_act[:, -1].clone()

                commit_traj_step[active_mask] = commit_pos_act
                commit_head_step[active_mask] = commit_head_act
                next_pos[active_mask] = next_pos_act
                next_head[active_mask] = next_head_act
                exec_pos_pair_10hz[active_mask] = commit_pos_act[:, -2:]
                exec_head_pair_10hz[active_mask] = commit_head_act[:, -2:]
                exec_valid_pair_10hz[active_mask] = True
                fine_pos_next[active_mask] = commit_pos_act
                fine_head_next[active_mask] = commit_head_act
                fine_valid_next[active_mask] = True
                fine_base_pos_next[active_mask] = current_pos_act
                fine_base_head_next[active_mask] = current_head_act

            pred_traj_10hz[:, t * self.shift : (t + 1) * self.shift] = commit_traj_step
            pred_head_10hz[:, t * self.shift : (t + 1) * self.shift] = commit_head_step

            next_pos_for_context = next_pos
            next_head_for_context = next_head
            next_valid = active_mask.clone()
            coarse_pos_list.append(next_pos_for_context.clone())
            coarse_head_list.append(next_head_for_context.clone())
            coarse_valid_list.append(next_valid.clone())

            valid_window = _append_step(valid_window, next_valid)
            pos_window = _append_step(pos_window, next_pos_for_context)
            head_window = _append_step(head_window, next_head_for_context)
            fine_pos_window = _append_step(fine_pos_window, fine_pos_next)
            fine_head_window = _append_step(fine_head_window, fine_head_next)
            fine_valid_window = _append_step(fine_valid_window, fine_valid_next)
            fine_base_pos_window = _append_step(fine_base_pos_window, fine_base_pos_next)
            fine_base_head_window = _append_step(fine_base_head_window, fine_base_head_next)
            head_vector_window = _append_step(
                head_vector_window, _heading_to_vector(next_head_for_context)
            )

            feat_a_next = self.agent_history_embedding(
                pos_a=pos_window[:, -1:],
                head_vector_a=head_vector_window[:, -1:],
                agent_type=agent_features["type"],
                agent_shape=agent_features["shape"],
                valid_mask=valid_window[:, -1:],
                fine_pos_a=fine_pos_window[:, -1:],
                fine_head_a=fine_head_window[:, -1:],
                fine_valid_mask=fine_valid_window[:, -1:],
                fine_base_pos_a=fine_base_pos_window[:, -1:],
                fine_base_head_a=fine_base_head_window[:, -1:],
            )
            feat_a = torch.cat([feat_a, feat_a_next], dim=1)

            if pos_window.shape[1] > max_context_steps:
                pos_window = pos_window[:, -max_context_steps:]
                head_window = head_window[:, -max_context_steps:]
                head_vector_window = head_vector_window[:, -max_context_steps:]
                valid_window = valid_window[:, -max_context_steps:]
                fine_pos_window = fine_pos_window[:, -max_context_steps:]
                fine_head_window = fine_head_window[:, -max_context_steps:]
                fine_valid_window = fine_valid_window[:, -max_context_steps:]
                fine_base_pos_window = fine_base_pos_window[:, -max_context_steps:]
                fine_base_head_window = fine_base_head_window[:, -max_context_steps:]
                feat_a = feat_a[:, -max_context_steps:]
                for key in feat_a_t_dict:
                    feat_a_t_dict[key] = feat_a_t_dict[key][:, -max_context_steps:]

        pred_pos = torch.stack(coarse_pos_list, dim=1)
        pred_head = torch.stack(coarse_head_list, dim=1)
        pred_valid = torch.stack(coarse_valid_list, dim=1)
        out_dict = {
            "pred_pos": pred_pos,
            "pred_head": pred_head,
            "pred_valid": pred_valid,
            "gt_pos_raw": agent_features["gt_pos_raw"],
            "gt_head_raw": agent_features["gt_head_raw"],
            "gt_valid_raw": agent_features["gt_valid_raw"],
            "gt_pos": agent_features["gt_pos"],
            "gt_head": agent_features["gt_heading"],
            "gt_valid": agent_features["valid_mask"],
            "pred_traj_10hz": pred_traj_10hz,
            "pred_head_10hz": pred_head_10hz,
            # Height is not rolled out; the reference value is repeated per step.
            "pred_z_10hz": agent_features["gt_z_raw"].unsqueeze(1).expand(-1, n_step_future_10hz),
        }
        if return_flow_2s_preview:
            out_dict["pred_flow_preview_traj"] = pred_flow_2s_traj
            out_dict["pred_flow_preview_valid"] = pred_flow_2s_valid
            out_dict["pred_flow_2s_traj"] = pred_flow_2s_traj
            out_dict["pred_flow_2s_valid"] = pred_flow_2s_valid
        return out_dict

    @torch.no_grad()
    def rollout_from_cache(
        self,
        rollout_cache: Dict[str, object],
        agent_features: TensorDict,
        map_feature: TensorDict,
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        scenario_sampling_seeds: torch.Tensor | None = None,
        scenario_sampling_signs: torch.Tensor | None = None,
        return_flow_2s_preview: bool = False,
        rollout_steps_2hz: int | None = None,
    ) -> TensorDict:
        """Runs the no-gradient closed-loop rollout for evaluation and submission.

        Args:
            rollout_cache: Initial state built by ``prepare_inference_cache``.
            agent_features: Agent-feature dict for evaluation.
            map_feature: Map encoder output.
            sampling_scheme: Flow sampling config.
            sampling_seed: Batch-wide seed.
            scenario_sampling_seeds: Per-scenario seeds. Shape ``[n_scenario]``.
            scenario_sampling_signs: Per-scenario noise signs. Shape ``[n_scenario]``.
            return_flow_2s_preview: Whether to store the preview.
            rollout_steps_2hz: Number of 0.5s blocks to run. ``None`` runs the full 8 seconds.

        Returns:
            TensorDict: Closed-loop rollout result.
        """
        return self._rollout_from_cache_impl(
            rollout_cache=rollout_cache,
            agent_features=agent_features,
            map_feature=map_feature,
            sampling_scheme=sampling_scheme,
            sampling_seed=sampling_seed,
            scenario_sampling_seeds=scenario_sampling_seeds,
            scenario_sampling_signs=scenario_sampling_signs,
            return_flow_2s_preview=return_flow_2s_preview,
            rollout_steps_2hz=rollout_steps_2hz,
        )

    def training_rollout_from_cache(
        self,
        rollout_cache: Dict[str, object],
        agent_features: TensorDict,
        map_feature: TensorDict,
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        scenario_sampling_seeds: torch.Tensor | None = None,
        scenario_sampling_signs: torch.Tensor | None = None,
        rollout_steps_2hz: int | None = None,
    ) -> TensorDict:
        """Runs the gradient-preserving closed-loop rollout for self-forced training.

        Args:
            rollout_cache: Initial state built by ``prepare_training_rollout_cache``.
            agent_features: Agent-feature dict in evaluation mode.
            map_feature: Map encoder output of the current Generator.
            sampling_scheme: Flow sampling config.
            sampling_seed: Batch-wide seed.
            scenario_sampling_seeds: Per-scenario seeds. Shape ``[n_scenario]``.
            scenario_sampling_signs: Per-scenario noise signs. Shape ``[n_scenario]``.
            rollout_steps_2hz: Number of 0.5s blocks to run. Default self-forced
                training passes ``flow_window_steps / 5``.

        Returns:
            TensorDict: N-second committed self-rollout result.
        """
        return self._rollout_from_cache_impl(
            rollout_cache=rollout_cache,
            agent_features=agent_features,
            map_feature=map_feature,
            sampling_scheme=sampling_scheme,
            sampling_seed=sampling_seed,
            scenario_sampling_seeds=scenario_sampling_seeds,
            scenario_sampling_signs=scenario_sampling_signs,
            return_flow_2s_preview=False,
            rollout_steps_2hz=rollout_steps_2hz,
        )

    def path_flow_velocity_for_anchor0(
        self,
        agent_features: TensorDict,
        map_feature: TensorDict,
        path_noisy_norm: torch.Tensor,
        tau: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> TensorDict:
        """Predicts the flow velocity for the noisy path of the first flow anchor."""
        if path_noisy_norm.numel() == 0:
            empty = path_noisy_norm.new_zeros(
                (0, self.flow_window_steps, self.flow_state_dim)
            )
            return {"velocity": empty, "clean": empty}
        if path_noisy_norm.shape[1:] != (
            self.flow_window_steps,
            self.flow_state_dim,
        ):
            raise ValueError(
                "path_noisy_norm must have shape "
                "[n_valid, flow_window_steps, flow_state_dim], "
                f"got {tuple(path_noisy_norm.shape)}."
            )
        if anchor_mask.dim() != 1:
            raise ValueError(
                f"anchor_mask must have shape [n_agent], got {tuple(anchor_mask.shape)}."
            )
        if int(anchor_mask.sum().item()) != int(path_noisy_norm.shape[0]):
            raise ValueError(
                "anchor_mask true count must match path_noisy_norm first dim, "
                f"got {int(anchor_mask.sum().item())} and {path_noisy_norm.shape[0]}."
            )

        ctx_hidden_pack = self._encode_context(
            pos_a=agent_features["ctx_sampled_pos"],
            head_a=agent_features["ctx_sampled_heading"],
            mask=agent_features["ctx_valid"],
            agent_features=agent_features,
            map_feature=map_feature,
        )
        if ctx_hidden_pack.shape[1] <= 1:
            raise ValueError(
                "path_flow_velocity_for_anchor0 requires one leading context token "
                f"plus anchor 0, got {ctx_hidden_pack.shape[1]} context tokens."
            )
        anchor_hidden = ctx_hidden_pack[:, 1:2, :]
        anchor_hidden_valid = self._pack_anchor_hidden(
            anchor_hidden,
            anchor_mask.bool().view(-1, 1),
        )
        velocity = self.flow_decoder(anchor_hidden_valid, path_noisy_norm, tau)
        clean = self.flow_ode.predict_clean_from_velocity(
            path_noisy_norm,
            velocity,
            tau,
        )
        return {"velocity": velocity, "clean": clean}

    @torch.no_grad()
    def inference(
        self,
        agent_features: TensorDict,
        map_feature: TensorDict,
        sampling_scheme: DictConfig,
    ) -> TensorDict:
        """Builds a fresh cache and runs one full-length closed-loop rollout from it."""
        cache = self.prepare_inference_cache(agent_features=agent_features, map_feature=map_feature)
        return self.rollout_from_cache(
            rollout_cache=cache,
            agent_features=agent_features,
            map_feature=map_feature,
            sampling_scheme=sampling_scheme,
        )
