# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

import torch
from torch_geometric.data import HeteroData

from src.data.datamodule import FlowTargetSidecarCollater
from src.models.agent_encoder import SMARTAgentEncoder
from src.data.continuous_agent_cache import (
    FLOW_CONTEXT_TOKEN_COUNT,
    build_context_fine_windows,
)


def test_context_fine_windows_use_pairwise_validity() -> None:
    num_agent = 2
    num_raw_step = 91
    pos = torch.arange(num_agent * num_raw_step * 2, dtype=torch.float32).view(
        num_agent,
        num_raw_step,
        2,
    )
    heading = torch.arange(num_agent * num_raw_step, dtype=torch.float32).view(
        num_agent,
        num_raw_step,
    )
    valid = torch.ones(num_agent, num_raw_step, dtype=torch.bool)
    valid[0, 3] = False

    context = build_context_fine_windows(
        pos=pos,
        heading=heading,
        valid=valid,
    )
    base_pos = context["ctx_fine_base_pos"]
    base_head = context["ctx_fine_base_heading"]
    fine_pos = context["ctx_fine_pos"]
    fine_head = context["ctx_fine_heading"]
    fine_valid = context["ctx_fine_valid"]

    assert base_pos.shape == (num_agent, FLOW_CONTEXT_TOKEN_COUNT, 2)
    assert base_head.shape == (num_agent, FLOW_CONTEXT_TOKEN_COUNT)
    assert fine_pos.shape == (num_agent, FLOW_CONTEXT_TOKEN_COUNT, 5, 2)
    assert fine_head.shape == (num_agent, FLOW_CONTEXT_TOKEN_COUNT, 5)
    assert fine_valid.shape == (num_agent, FLOW_CONTEXT_TOKEN_COUNT, 5)

    assert fine_valid[0, 0].tolist() == [True, True, False, False, True]
    assert not bool(fine_valid[0, 0].all())
    assert bool(fine_valid[0, 1].all())
    assert torch.all(fine_pos[0, 0, 2] == 0)
    assert torch.all(fine_pos[0, 0, 3] == 0)
    assert torch.all(base_pos[0, 0] == 0)


def test_fine_history_agent_embedding_shape_and_invalid_zero() -> None:
    torch.manual_seed(7)
    hidden_dim = 16
    encoder = SMARTAgentEncoder(
        hidden_dim=hidden_dim,
        num_historical_steps=11,
        num_future_steps=80,
        time_span=30,
        pl2a_radius=30.0,
        a2a_radius=60.0,
        num_freq_bands=4,
        num_layers=1,
        num_heads=2,
        head_dim=8,
        dropout=0.0,
        hist_drop_prob=0.0,
    )

    num_agent = 3
    num_step = FLOW_CONTEXT_TOKEN_COUNT
    fine_steps = 5
    pos = torch.randn(num_agent, num_step, 2)
    head = torch.randn(num_agent, num_step)
    fine_pos = torch.randn(num_agent, num_step, fine_steps, 2)
    fine_head = torch.randn(num_agent, num_step, fine_steps)
    fine_valid = torch.ones(num_agent, num_step, fine_steps, dtype=torch.bool)
    valid = torch.ones(num_agent, num_step, dtype=torch.bool)
    fine_valid[1, 2] = False
    valid[1, 2] = False

    feat = encoder.agent_history_embedding(
        pos_a=pos,
        head_vector_a=torch.stack([head.cos(), head.sin()], dim=-1),
        agent_type=torch.tensor([0, 1, 2]),
        agent_shape=torch.ones(num_agent, 3),
        valid_mask=valid,
        fine_pos_a=fine_pos,
        fine_head_a=fine_head,
        fine_valid_mask=fine_valid,
        fine_base_pos_a=pos,
        fine_base_head_a=head,
    )

    assert feat.shape == (num_agent, num_step, hidden_dim)
    assert torch.all(feat[1, 2] == 0)
    assert torch.linalg.vector_norm(feat[0, 0]) > 0


def test_flow_sidecar_collater_preserves_minimal_target_rows() -> None:
    def payload(num_agent: int, offset: float) -> dict:
        flow_train_mask = torch.zeros((num_agent, 16), dtype=torch.bool)
        flow_train_mask[0, 0] = True
        flow_train_mask[-1, 1] = True
        return {
            "metadata": {"scenario_id": f"scenario_{offset}", "fingerprint": "unit"},
            "map": {"token_idx": torch.tensor([int(offset)], dtype=torch.long)},
            "agent": {
                "flow_train_mask": flow_train_mask,
                "flow_train_clean_norm": torch.tensor([[offset], [offset + 1.0]]),
                "flow_train_clean_metric_norm": torch.tensor(
                    [[offset + 10.0], [offset + 11.0]]
                ),
                "flow_train_loss_mask": torch.ones((2, 1), dtype=torch.bool),
            },
        }

    collated = FlowTargetSidecarCollater()._collate_payloads(
        [payload(1, 3.0), payload(2, 7.0)]
    )
    agent = collated["agent"]

    assert tuple(agent["flow_train_mask"].shape) == (3, 16)
    assert agent["flow_train_clean_norm"].flatten().tolist() == [3.0, 7.0, 4.0, 8.0]
    assert set(agent) == {
        "flow_train_mask",
        "flow_train_clean_norm",
        "flow_train_clean_metric_norm",
        "flow_train_loss_mask",
    }


def test_flow_sidecar_collater_ignores_optional_legacy_cache_fields() -> None:
    def sample(scenario_id: str, include_legacy_field: bool) -> HeteroData:
        data = HeteroData()
        data["agent"].position = torch.zeros((1, 91, 3))
        if include_legacy_field:
            data["agent"].control_aligned_future_pos = torch.zeros((1, 80, 2))
        data.flow_target_sidecar_payload = {
            "metadata": {"scenario_id": scenario_id, "fingerprint": "unit"},
            "map": {"token_idx": torch.tensor([0])},
            "agent": {"flow_train_mask": torch.zeros((1, 16), dtype=torch.bool)},
        }
        return data

    batch = FlowTargetSidecarCollater()(
        [sample("with_legacy", True), sample("without_legacy", False)]
    )

    assert "control_aligned_future_pos" not in batch["agent"]
    assert tuple(batch["agent"].position.shape) == (2, 91, 3)
