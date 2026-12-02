# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import torch

from src.models.flow_agent_decoder import SMARTFlowAgentDecoder
from src.controls.kinematics import VEHICLE_TYPE_ID
from src.models.self_forced_path_flow import (
    build_anchor0_normalized_committed_control,
    build_anchor0_normalized_committed_path,
    build_anchor_normalized_committed_path,
    build_packed_normalized_committed_control,
)


CONTROL_YAW_SCALE_KWARGS = {
    "vehicle_yaw_scale_rad": 0.025,
    "pedestrian_yaw_scale_rad": 0.20,
    "cyclist_yaw_scale_rad": 0.06,
}


class _IdentityFlowDecoder:
    def __call__(
        self,
        anchor_hidden: torch.Tensor,
        path_noisy_norm: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        return path_noisy_norm + anchor_hidden[:, :1].unsqueeze(-1).expand_as(
            path_noisy_norm
        )


class _IdentityFlowOde:
    def predict_clean_from_velocity(
        self,
        x_t: torch.Tensor,
        velocity: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        return velocity


def _build_stub_decoder(ctx_hidden_pack: torch.Tensor) -> SMARTFlowAgentDecoder:
    decoder = SMARTFlowAgentDecoder.__new__(SMARTFlowAgentDecoder)
    decoder.flow_window_steps = 4
    decoder.flow_state_dim = 3
    decoder.flow_decoder = _IdentityFlowDecoder()
    decoder.flow_ode = _IdentityFlowOde()
    decoder._encode_context = lambda **kwargs: ctx_hidden_pack
    return decoder


def _build_ctx_agent_features(num_agent: int, n_token: int = 18) -> dict:
    return {
        "ctx_sampled_pos": torch.zeros((num_agent, n_token, 2)),
        "ctx_sampled_heading": torch.zeros((num_agent, n_token)),
        "ctx_valid": torch.ones((num_agent, n_token), dtype=torch.bool),
    }


def test_path_flow_velocity_uses_anchor0_context_slot() -> None:
    num_agent, n_token, hidden = 3, 18, 2
    ctx_hidden_pack = torch.zeros(num_agent, n_token, hidden)
    for agent_idx in range(num_agent):
        for token_idx in range(n_token):
            ctx_hidden_pack[agent_idx, token_idx, 0] = agent_idx * 100 + token_idx

    decoder = _build_stub_decoder(ctx_hidden_pack)
    anchor_mask = torch.tensor([True, False, True])
    path_noisy_norm = torch.zeros(
        int(anchor_mask.sum()),
        decoder.flow_window_steps,
        decoder.flow_state_dim,
    )
    out = decoder.path_flow_velocity_for_anchor0(
        agent_features=_build_ctx_agent_features(num_agent),
        map_feature={},
        path_noisy_norm=path_noisy_norm,
        tau=torch.rand(int(anchor_mask.sum())),
        anchor_mask=anchor_mask,
    )
    torch.testing.assert_close(
        out["velocity"][:, 0, 0],
        torch.tensor([1.0, 201.0]),
    )


def test_anchor0_normalized_path_matches_direct_origin() -> None:
    torch.manual_seed(2)
    num_agent, t_rollout, flow_window = 3, 25, 20
    pred_traj = torch.randn(num_agent, t_rollout, 2)
    pred_head = torch.randn(num_agent, t_rollout)
    agent_features = {
        "ctx_sampled_pos": torch.randn(num_agent, 18, 2),
        "ctx_sampled_heading": torch.randn(num_agent, 18),
    }
    expected = build_anchor0_normalized_committed_path(
        pred_traj_10hz=pred_traj,
        pred_head_10hz=pred_head,
        agent_features=agent_features,
        flow_window_steps=flow_window,
    )
    actual = build_anchor_normalized_committed_path(
        pred_traj_10hz=pred_traj,
        pred_head_10hz=pred_head,
        current_pos=agent_features["ctx_sampled_pos"][:, 1],
        current_head=agent_features["ctx_sampled_heading"][:, 1],
        flow_window_steps=flow_window,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_packed_control_matches_anchor0_control() -> None:
    committed_path_norm = torch.tensor(
        [
            [
                [1.0 / 20.0, 0.2 / 20.0, 1.0, 0.0],
                [2.0 / 20.0, 0.5 / 20.0, 0.9800666, 0.1986693],
            ]
        ],
        dtype=torch.float32,
    )
    agent_features = {"type": torch.tensor([VEHICLE_TYPE_ID])}
    anchor_mask = torch.tensor([True])

    expected = build_anchor0_normalized_committed_control(
        committed_path_norm=committed_path_norm,
        agent_features=agent_features,
        anchor_mask=anchor_mask,
        pos_scale_m=1.0,
        **CONTROL_YAW_SCALE_KWARGS,
    )
    actual = build_packed_normalized_committed_control(
        committed_path_norm=committed_path_norm,
        agent_type=agent_features["type"][anchor_mask],
        agent_length=None,
        pos_scale_m=1.0,
        **CONTROL_YAW_SCALE_KWARGS,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
