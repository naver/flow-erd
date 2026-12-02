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

import torch.nn as nn
from omegaconf import DictConfig
from torch import Tensor

from src.controls.kinematics import DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD
from .flow_agent_decoder import SMARTFlowAgentDecoder
from .map_decoder import SMARTMapDecoder


class SMARTFlowDecoder(nn.Module):
    """Map encoder and flow agent decoder behind a single module.

    The map branch is run once per scene; every other method forwards its
    inputs to the agent branch, so this class holds no parameters of its own.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_freq_bands: int,
        num_heads: int,
        head_dim: int,
        dropout: float,
        num_map_layers: int,
        pl2pl_radius: float,
        num_agent_layers: int,
        num_historical_steps: int,
        num_future_steps: int,
        time_span: int | None,
        pl2a_radius: float,
        a2a_radius: float,
        hist_drop_prob: float,
        flow_dim: int,
        flow_num_chunk_heads: int,
        flow_num_chunk_layers: int,
        flow_window_steps: int = 20,
        sample_steps: int = 16,
        control_pos_scale_m: float = 1.0,
        control_vehicle_no_slip_point_ratio: float = 0.0,
        control_cyclist_no_slip_point_ratio: float = 0.0,
        control_vehicle_yaw_scale_rad: float = DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD,
        control_pedestrian_yaw_scale_rad: float = 0.20,
        control_cyclist_yaw_scale_rad: float = 0.06,
    ) -> None:
        super().__init__()
        # Attention width and Fourier-embedding settings are common to both branches.
        shared = {
            "hidden_dim": hidden_dim,
            "num_freq_bands": num_freq_bands,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "dropout": dropout,
        }
        # Register the map branch before the agent branch: the order decides the
        # state_dict keys and the parameter walk, so checkpoints depend on it.
        self.map_encoder = SMARTMapDecoder(
            num_layers=num_map_layers,
            pl2pl_radius=pl2pl_radius,
            **shared,
        )
        self.agent_encoder = SMARTFlowAgentDecoder(
            num_layers=num_agent_layers,
            num_historical_steps=num_historical_steps,
            num_future_steps=num_future_steps,
            hist_drop_prob=hist_drop_prob,
            time_span=time_span,
            pl2a_radius=pl2a_radius,
            a2a_radius=a2a_radius,
            flow_dim=flow_dim,
            flow_num_chunk_heads=flow_num_chunk_heads,
            flow_num_chunk_layers=flow_num_chunk_layers,
            flow_window_steps=flow_window_steps,
            sample_steps=sample_steps,
            control_pos_scale_m=control_pos_scale_m,
            control_vehicle_no_slip_point_ratio=control_vehicle_no_slip_point_ratio,
            control_cyclist_no_slip_point_ratio=control_cyclist_no_slip_point_ratio,
            control_vehicle_yaw_scale_rad=control_vehicle_yaw_scale_rad,
            control_pedestrian_yaw_scale_rad=control_pedestrian_yaw_scale_rad,
            control_cyclist_yaw_scale_rad=control_cyclist_yaw_scale_rad,
            **shared,
        )

    def encode_map(self, tokenized_map: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.map_encoder(tokenized_map)

    def forward_from_map_feature(
        self,
        map_feature: dict[str, Tensor],
        agent_features: dict[str, Tensor],
        anchor_mask_key: str = "flow_eval_mask",
    ) -> dict[str, Tensor]:
        flow_clean_norm_key = {
            "flow_train_mask": "flow_train_clean_norm",
            "flow_eval_mask": "flow_eval_clean_norm",
        }[anchor_mask_key]
        flow_clean_metric_norm_key = {
            "flow_train_mask": "flow_train_clean_metric_norm",
            "flow_eval_mask": "flow_eval_clean_metric_norm",
        }[anchor_mask_key]
        flow_loss_mask = (
            agent_features["flow_train_loss_mask"]
            if anchor_mask_key == "flow_train_mask"
            else None
        )
        flow_agent_type_key = {
            "flow_train_mask": "flow_train_agent_type",
            "flow_eval_mask": "flow_eval_agent_type",
        }[anchor_mask_key]
        flow_agent_length_key = {
            "flow_train_mask": "flow_train_agent_length",
            "flow_eval_mask": "flow_eval_agent_length",
        }[anchor_mask_key]
        return self.agent_encoder(
            agent_features=agent_features,
            map_feature=map_feature,
            anchor_mask=agent_features[anchor_mask_key],
            flow_clean_norm=agent_features[flow_clean_norm_key],
            flow_agent_type=agent_features.get(flow_agent_type_key),
            flow_agent_length=agent_features.get(flow_agent_length_key),
            flow_loss_mask=flow_loss_mask,
            flow_clean_metric_norm=agent_features.get(flow_clean_metric_norm_key),
        )

    def build_anchor_context_from_map_feature(
        self,
        map_feature: dict[str, Tensor],
        agent_features: dict[str, Tensor],
        anchor_mask_key: str = "flow_eval_mask",
    ) -> dict[str, Tensor]:
        flow_clean_norm_key = {
            "flow_train_mask": "flow_train_clean_norm",
            "flow_eval_mask": "flow_eval_clean_norm",
        }[anchor_mask_key]
        flow_clean_metric_norm_key = {
            "flow_train_mask": "flow_train_clean_metric_norm",
            "flow_eval_mask": "flow_eval_clean_metric_norm",
        }[anchor_mask_key]
        flow_loss_mask = (
            agent_features["flow_train_loss_mask"]
            if anchor_mask_key == "flow_train_mask"
            else None
        )
        flow_agent_type_key = {
            "flow_train_mask": "flow_train_agent_type",
            "flow_eval_mask": "flow_eval_agent_type",
        }[anchor_mask_key]
        flow_agent_length_key = {
            "flow_train_mask": "flow_train_agent_length",
            "flow_eval_mask": "flow_eval_agent_length",
        }[anchor_mask_key]
        return self.agent_encoder.build_anchor_context(
            agent_features=agent_features,
            map_feature=map_feature,
            anchor_mask=agent_features[anchor_mask_key],
            flow_clean_norm=agent_features[flow_clean_norm_key],
            flow_agent_type=agent_features.get(flow_agent_type_key),
            flow_agent_length=agent_features.get(flow_agent_length_key),
            flow_loss_mask=flow_loss_mask,
            flow_clean_metric_norm=agent_features.get(flow_clean_metric_norm_key),
        )

    def build_anchor_context(
        self,
        tokenized_map: dict[str, Tensor],
        agent_features: dict[str, Tensor],
        anchor_mask_key: str = "flow_eval_mask",
    ) -> dict[str, Tensor]:
        map_feature = self.encode_map(tokenized_map)
        return self.build_anchor_context_from_map_feature(
            map_feature=map_feature,
            agent_features=agent_features,
            anchor_mask_key=anchor_mask_key,
        )

    def forward(
        self,
        tokenized_map: dict[str, Tensor],
        agent_features: dict[str, Tensor],
        anchor_mask_key: str = "flow_eval_mask",
    ) -> dict[str, Tensor]:
        map_feature = self.encode_map(tokenized_map)
        return self.forward_from_map_feature(
            map_feature=map_feature,
            agent_features=agent_features,
            anchor_mask_key=anchor_mask_key,
        )

    def prepare_inference_cache(
        self,
        agent_features: dict[str, Tensor],
        map_feature: dict[str, Tensor],
    ) -> dict[str, object]:
        return self.agent_encoder.prepare_inference_cache(
            agent_features=agent_features,
            map_feature=map_feature,
        )

    def prepare_training_rollout_cache(
        self,
        agent_features: dict[str, Tensor],
        map_feature: dict[str, Tensor],
    ) -> dict[str, object]:
        """Builds a gradient-preserving rollout cache for self-forced training.

        Args:
            agent_features: Agent-state feature dict in evaluation mode.
            map_feature: Map features produced by the current decoder.

        Returns:
            dict[str, object]: Initial cache used for the N-second self-rollout.
        """
        return self.agent_encoder.prepare_training_rollout_cache(
            agent_features=agent_features,
            map_feature=map_feature,
        )

    def rollout_from_cache(
        self,
        rollout_cache: dict[str, object],
        agent_features: dict[str, Tensor],
        map_feature: dict[str, Tensor],
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        scenario_sampling_seeds: Tensor | None = None,
        scenario_sampling_signs: Tensor | None = None,
        return_flow_2s_preview: bool = False,
        rollout_steps_2hz: int | None = None,
    ) -> dict[str, Tensor]:
        return self.agent_encoder.rollout_from_cache(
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
        rollout_cache: dict[str, object],
        agent_features: dict[str, Tensor],
        map_feature: dict[str, Tensor],
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        scenario_sampling_seeds: Tensor | None = None,
        scenario_sampling_signs: Tensor | None = None,
        rollout_steps_2hz: int | None = None,
    ) -> dict[str, Tensor]:
        """Runs a gradient-preserving closed-loop rollout for self-forced training.

        Args:
            rollout_cache: Initial state built by ``prepare_training_rollout_cache``.
            agent_features: Agent-state feature dict in evaluation mode.
            map_feature: Map features produced by the current decoder.
            sampling_scheme: Flow sampling settings.
            sampling_seed: Seed shared across the batch.
            scenario_sampling_seeds: Per-scenario seeds. Shape ``[n_scenario]``.
            rollout_steps_2hz: Number of 0.5s blocks to run. ``None`` runs the
                full evaluation horizon.

        Returns:
            dict[str, Tensor]: Committed self-rollout results.
        """
        return self.agent_encoder.training_rollout_from_cache(
            rollout_cache=rollout_cache,
            agent_features=agent_features,
            map_feature=map_feature,
            sampling_scheme=sampling_scheme,
            sampling_seed=sampling_seed,
            scenario_sampling_seeds=scenario_sampling_seeds,
            scenario_sampling_signs=scenario_sampling_signs,
            rollout_steps_2hz=rollout_steps_2hz,
        )

    def path_flow_velocity_for_anchor0(
        self,
        agent_features: dict[str, Tensor],
        map_feature: dict[str, Tensor],
        path_noisy_norm: Tensor,
        tau: Tensor,
        anchor_mask: Tensor,
    ) -> dict[str, Tensor]:
        """Computes velocity and clean estimates for the noisy N-second path of the first flow anchor.

        Args:
            agent_features: Agent-state feature dict in evaluation mode.
            map_feature: Map features produced directly by this decoder.
            path_noisy_norm: Noisy path. Shape ``[n_valid_agent, flow_window_steps, 4]``.
            tau: Flow interpolation time. Shape ``[n_valid_agent]``.
            anchor_mask: Agent mask used at the first anchor. Shape ``[n_agent]``.

        Returns:
            dict[str, Tensor]: Dict containing ``velocity`` and ``clean``.
        """
        return self.agent_encoder.path_flow_velocity_for_anchor0(
            agent_features=agent_features,
            map_feature=map_feature,
            path_noisy_norm=path_noisy_norm,
            tau=tau,
            anchor_mask=anchor_mask,
        )

    def sample_open_loop_future(
        self,
        anchor_hidden: Tensor,
        anchor_mask: Tensor,
        sampling_scheme: DictConfig,
        sampling_seed: int | None = None,
        backprop_last_k: int | None = None,
    ) -> Tensor:
        """Generates the 2s future via the actual generation path from fixed context.

        Args:
            anchor_hidden: Context for all anchors.
                Shape ``[n_agent, n_anchor, hidden_dim]``.
            anchor_mask: Which anchors are actually evaluated.
                Shape ``[n_agent, n_anchor]``.
            sampling_scheme: Sampling step count, method, and noise scale settings.
            sampling_seed: Fixed seed so each validation produces the same samples.

        Returns:
            Tensor: Generated normalized 2s future.
                Shape ``[n_valid_anchor, 20, 4]``.
        """
        return self.agent_encoder.sample_open_loop_future(
            anchor_hidden=anchor_hidden,
            anchor_mask=anchor_mask,
            sampling_scheme=sampling_scheme,
            sampling_seed=sampling_seed,
            backprop_last_k=backprop_last_k,
        )

    def flow_norm_to_pose_metric_norm(
        self,
        value: Tensor,
        agent_type: Tensor | None,
        agent_length: Tensor | None = None,
    ) -> Tensor:
        return self.agent_encoder.flow_norm_to_pose_metric_norm(
            value=value,
            agent_type=agent_type,
            agent_length=agent_length,
        )

    def inference(
        self,
        tokenized_map: dict[str, Tensor],
        agent_features: dict[str, Tensor],
        sampling_scheme: DictConfig,
    ) -> dict[str, Tensor]:
        """Encodes the map once, then rolls the agents out from a fresh inference cache."""
        map_feature = self.encode_map(tokenized_map)
        rollout_cache = self.prepare_inference_cache(agent_features, map_feature)
        return self.rollout_from_cache(
            rollout_cache=rollout_cache,
            agent_features=agent_features,
            map_feature=map_feature,
            sampling_scheme=sampling_scheme,
        )
