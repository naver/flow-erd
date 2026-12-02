# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from types import SimpleNamespace

import torch

from src.models.smart_flow import SMARTFlow
from src.models.self_forced_path_flow import (
    build_anchor0_normalized_committed_path,
    build_packed_normalized_committed_control,
)


def _build_stub_model(flow_window_steps: int = 20) -> SimpleNamespace:
    return SimpleNamespace(
        flow_window_steps=flow_window_steps,
        encoder=SimpleNamespace(
            agent_encoder=SimpleNamespace(
                control_pos_scale_m=1.0,
                control_vehicle_yaw_scale_rad=0.025,
                control_pedestrian_yaw_scale_rad=0.20,
                control_cyclist_yaw_scale_rad=0.06,
                control_vehicle_no_slip_point_ratio=0.0,
                control_cyclist_no_slip_point_ratio=0.0,
            )
        ),
    )


def test_pack_committed_rollout_matches_previous_anchor0_default() -> None:
    torch.manual_seed(0)
    num_agent = 4
    stub = _build_stub_model()
    rollout = {
        "pred_traj_10hz": torch.randn(num_agent, 20, 2),
        "pred_head_10hz": torch.randn(num_agent, 20),
    }
    agent_features = {
        "ctx_sampled_pos": torch.randn(num_agent, 18, 2),
        "ctx_sampled_heading": torch.randn(num_agent, 18),
        "flow_eval_mask": torch.rand(num_agent, 16) > 0.3,
        "type": torch.zeros(num_agent, dtype=torch.long),
    }

    packed, anchor_mask = SMARTFlow._pack_self_forced_committed_rollout(
        stub,
        rollout=rollout,
        agent_features=agent_features,
    )

    expected_mask = agent_features["flow_eval_mask"][:, 0].bool()
    expected_path = build_anchor0_normalized_committed_path(
        pred_traj_10hz=rollout["pred_traj_10hz"],
        pred_head_10hz=rollout["pred_head_10hz"],
        agent_features=agent_features,
        flow_window_steps=stub.flow_window_steps,
    )
    expected = build_packed_normalized_committed_control(
        committed_path_norm=expected_path[expected_mask],
        agent_type=agent_features["type"][expected_mask],
        agent_length=None,
        pos_scale_m=1.0,
        vehicle_yaw_scale_rad=0.025,
        pedestrian_yaw_scale_rad=0.20,
        cyclist_yaw_scale_rad=0.06,
    )

    assert torch.equal(anchor_mask, expected_mask)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)
