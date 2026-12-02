# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.models.agent_encoder import SMARTAgentEncoder
from src.models.flow_agent_decoder import SMARTFlowAgentDecoder
from src.models.smart_flow import SMARTFlow


class _RecordingEmbedding:
    def __init__(self) -> None:
        self.continuous_inputs: torch.Tensor | None = None

    def __call__(self, continuous_inputs, categorical_embs=None):
        self.continuous_inputs = continuous_inputs.detach().clone()
        return torch.zeros((continuous_inputs.shape[0], 1), device=continuous_inputs.device)


class _IdentityAttention:
    def __call__(self, inputs, relation, edge_index):
        if isinstance(inputs, tuple):
            return inputs[1]
        return inputs


class _ZeroFlowODE:
    def __init__(self, decoder: SMARTFlowAgentDecoder) -> None:
        self.decoder = decoder

    def generate(self, x_init, model_fn, steps, **kwargs):
        return x_init.new_zeros(
            (x_init.shape[0], self.decoder.flow_window_steps, self.decoder.flow_state_dim)
        )


class _StraightCommitBridge:
    def commit(self, y_hat_norm, current_pos, current_head, agent_type=None, agent_length=None):
        offsets = torch.arange(1, 6, device=current_pos.device, dtype=current_pos.dtype).view(1, 5, 1)
        commit_pos = current_pos.unsqueeze(1) + torch.cat([offsets, offsets.new_zeros(offsets.shape)], dim=-1)
        commit_head = current_head.unsqueeze(1).expand(-1, 5)
        return commit_pos, commit_head, None, None

def _make_encoder(hidden_dim: int = 16) -> SMARTAgentEncoder:
    return SMARTAgentEncoder(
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


def _make_full_decoder(hidden_dim: int = 8) -> SMARTFlowAgentDecoder:
    return SMARTFlowAgentDecoder(
        hidden_dim=hidden_dim,
        num_historical_steps=11,
        num_future_steps=10,
        flow_window_steps=5,
        time_span=30,
        pl2a_radius=30.0,
        a2a_radius=60.0,
        num_freq_bands=4,
        num_layers=1,
        num_heads=2,
        head_dim=4,
        dropout=0.0,
        hist_drop_prob=0.0,
        flow_dim=8,
        flow_num_chunk_heads=2,
        flow_num_chunk_layers=1,
    )


def _make_rollout_decoder() -> SMARTFlowAgentDecoder:
    decoder = SMARTFlowAgentDecoder.__new__(SMARTFlowAgentDecoder)
    decoder.hidden_dim = 1
    decoder.shift = 5
    decoder.num_historical_steps = 11
    decoder.num_future_steps = 10
    decoder.flow_window_steps = 5
    decoder.flow_state_dim = 4
    decoder.sample_steps = 1
    decoder.num_layers = 1
    decoder.a2a_radius = 100.0
    decoder.flow_ode = _ZeroFlowODE(decoder)
    decoder.flow_decoder = lambda hidden, x_t, tau: x_t
    decoder.commit_bridge = _StraightCommitBridge()
    decoder.r_a2a_emb = _RecordingEmbedding()
    decoder.t_attn_layers = [_IdentityAttention()]
    decoder.pt2a_attn_layers = [_IdentityAttention()]
    decoder.a2a_attn_layers = [_IdentityAttention()]
    decoder.build_temporal_edge = lambda *args, **kwargs: (
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((0, 1)),
    )
    decoder.build_map2agent_edge = lambda *args, **kwargs: (
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((0, 1)),
    )
    return decoder


def _fine_windows_from_pos(pos: torch.Tensor, heading: torch.Tensor, valid: torch.Tensor):
    fine_pos = pos.unsqueeze(2).expand(-1, -1, 5, -1).clone()
    fine_head = heading.unsqueeze(2).expand(-1, -1, 5).clone()
    fine_valid = valid.unsqueeze(2).expand(-1, -1, 5).clone()
    fine_base_pos = pos.clone()
    fine_base_head = heading.clone()
    return fine_pos, fine_head, fine_valid, fine_base_pos, fine_base_head


def _empty_map_feature(hidden_dim: int = 1):
    return {
        "pt_token": torch.zeros((0, hidden_dim), dtype=torch.float32),
        "position": torch.zeros((0, 2), dtype=torch.float32),
        "orientation": torch.zeros(0, dtype=torch.float32),
        "batch": torch.zeros(0, dtype=torch.long),
    }


def test_fine_history_embedding_requires_validity_mask() -> None:
    encoder = _make_encoder()
    pos = torch.zeros(1, 2, 2)
    head = torch.zeros(1, 2)
    fine_pos, fine_head, fine_valid, fine_base_pos, fine_base_head = _fine_windows_from_pos(
        pos,
        head,
        torch.ones(1, 2, dtype=torch.bool),
    )

    with pytest.raises(ValueError, match="valid_mask is required"):
        encoder.agent_history_embedding(
            pos_a=pos,
            head_vector_a=torch.stack([head.cos(), head.sin()], dim=-1),
            agent_type=torch.zeros(1, dtype=torch.long),
            agent_shape=torch.ones((1, 3)),
            valid_mask=None,
            fine_pos_a=fine_pos,
            fine_head_a=fine_head,
            fine_valid_mask=fine_valid,
            fine_base_pos_a=fine_base_pos,
            fine_base_head_a=fine_base_head,
        )


def test_fine_history_embedding_requires_fine_windows() -> None:
    encoder = _make_encoder()
    pos = torch.zeros(1, 2, 2)
    head = torch.zeros(1, 2)

    with pytest.raises(ValueError, match="fine_pos/head/valid"):
        encoder.agent_history_embedding(
            pos_a=pos,
            head_vector_a=torch.stack([head.cos(), head.sin()], dim=-1),
            agent_type=torch.zeros(1, dtype=torch.long),
            agent_shape=torch.ones((1, 3)),
            valid_mask=torch.ones(1, 2, dtype=torch.bool),
        )


def test_interaction_edge_uses_geometry_only_and_skips_invalid_nodes() -> None:
    decoder = _make_rollout_decoder()
    pos_a = torch.tensor(
        [
            [[0.0, 0.0]],
            [[1.0, 0.0]],
            [[2.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    head_a = torch.zeros(3, 1)
    head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)
    mask = torch.tensor([[True], [False], [True]])
    batch_s = torch.zeros(3, dtype=torch.long)

    edge_index, _ = decoder.build_interaction_edge(
        pos_a=pos_a,
        head_a=head_a,
        head_vector_a=head_vector_a,
        batch_s=batch_s,
        mask=mask,
    )

    assert decoder.r_a2a_emb.continuous_inputs is not None
    assert decoder.r_a2a_emb.continuous_inputs.shape[-1] == 3
    assert 1 not in edge_index.reshape(-1).tolist()
    assert edge_index.shape[1] == 2


def test_open_loop_context_passes_fine_history_to_node_embedding() -> None:
    decoder = _make_full_decoder(hidden_dim=8)
    n_agent = 3
    n_step = 3
    pos = torch.randn(n_agent, n_step, 2)
    head = torch.randn(n_agent, n_step)
    valid = torch.ones(n_agent, n_step, dtype=torch.bool)
    fine_pos, fine_head, fine_valid, fine_base_pos, fine_base_head = _fine_windows_from_pos(
        pos,
        head,
        valid,
    )
    agent_features = {
        "type": torch.zeros(n_agent, dtype=torch.long),
        "shape": torch.ones((n_agent, 3), dtype=torch.float32),
        "batch": torch.zeros(n_agent, dtype=torch.long),
        "num_graphs": 1,
        "ctx_fine_pos": fine_pos,
        "ctx_fine_heading": fine_head,
        "ctx_fine_valid": fine_valid,
        "ctx_fine_base_pos": fine_base_pos,
        "ctx_fine_base_heading": fine_base_head,
    }
    recorded: dict[str, torch.Tensor] = {}

    def record_agent_history_embedding(**kwargs):
        for key in [
            "fine_pos_a",
            "fine_head_a",
            "fine_valid_mask",
            "fine_base_pos_a",
            "fine_base_head_a",
        ]:
            recorded[key] = kwargs[key].detach().clone()
        return pos.new_zeros((n_agent, n_step, decoder.hidden_dim))

    decoder.agent_history_embedding = record_agent_history_embedding
    decoder.build_temporal_edge = lambda *args, **kwargs: (
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((0, decoder.hidden_dim)),
    )
    decoder.build_interaction_edge = lambda *args, **kwargs: (
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((0, decoder.hidden_dim)),
    )
    decoder.build_map2agent_edge = lambda *args, **kwargs: (
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((0, decoder.hidden_dim)),
    )

    out = decoder._encode_context(
        pos_a=pos,
        head_a=head,
        mask=valid,
        agent_features=agent_features,
        map_feature=_empty_map_feature(hidden_dim=decoder.hidden_dim),
    )

    assert out.shape == (n_agent, n_step, decoder.hidden_dim)
    torch.testing.assert_close(recorded["fine_pos_a"], fine_pos)
    torch.testing.assert_close(recorded["fine_head_a"], fine_head)
    torch.testing.assert_close(recorded["fine_valid_mask"], fine_valid)
    torch.testing.assert_close(recorded["fine_base_pos_a"], fine_base_pos)
    torch.testing.assert_close(recorded["fine_base_head_a"], fine_base_head)


def _make_rollout_cache_for_update_test():
    n_agent = 3
    valid = torch.ones((n_agent, 2), dtype=torch.bool)
    pos = torch.zeros((n_agent, 2, 2), dtype=torch.float32)
    pos[2, 1] = torch.tensor([1.0, 0.0])
    heading = torch.zeros((n_agent, 2), dtype=torch.float32)
    fine_pos, fine_head, fine_valid, fine_base_pos, fine_base_head = _fine_windows_from_pos(
        pos,
        heading,
        valid,
    )
    agent_features = {
        "type": torch.zeros(n_agent, dtype=torch.long),
        "shape": torch.ones((n_agent, 3), dtype=torch.float32),
        "batch": torch.zeros(n_agent, dtype=torch.long),
        "num_graphs": 1,
        "gt_pos": pos.clone(),
        "gt_heading": heading.clone(),
        "valid_mask": valid.clone(),
        "gt_pos_raw": torch.zeros((n_agent, 12, 2), dtype=torch.float32),
        "gt_head_raw": torch.zeros((n_agent, 12), dtype=torch.float32),
        "gt_valid_raw": torch.ones((n_agent, 12), dtype=torch.bool),
        "gt_z_raw": torch.zeros(n_agent, dtype=torch.float32),
    }
    return {
        "n_agent": n_agent,
        "n_step_future_10hz": 10,
        "n_step_future_2hz": 2,
        "max_context_steps": 14,
        "pos_window": pos.clone(),
        "head_window": heading.clone(),
        "head_vector_window": torch.stack([heading.cos(), heading.sin()], dim=-1),
        "valid_window": valid.clone(),
        "fine_pos_window": fine_pos.clone(),
        "fine_head_window": fine_head.clone(),
        "fine_valid_window": fine_valid.clone(),
        "fine_base_pos_window": fine_base_pos.clone(),
        "fine_base_head_window": fine_base_head.clone(),
        "exec_pos_pair_10hz": torch.zeros((n_agent, 2, 2), dtype=torch.float32),
        "exec_head_pair_10hz": torch.zeros((n_agent, 2), dtype=torch.float32),
        "exec_valid_pair_10hz": torch.ones((n_agent, 2), dtype=torch.bool),
        "feat_a": torch.zeros((n_agent, 2, 1), dtype=torch.float32),
        "feat_a_now": torch.zeros((n_agent, 1), dtype=torch.float32),
        "feat_a_t_dict": {},
    }, agent_features


def test_closed_loop_update_appends_executed_fine_history_segment() -> None:
    decoder = _make_rollout_decoder()
    rollout_cache, agent_features = _make_rollout_cache_for_update_test()
    recorded_next: dict[str, torch.Tensor] = {}

    def record_next_embedding(**kwargs):
        recorded_next["fine_pos_a"] = kwargs["fine_pos_a"].detach().clone()
        recorded_next["fine_head_a"] = kwargs["fine_head_a"].detach().clone()
        recorded_next["fine_valid_mask"] = kwargs["fine_valid_mask"].detach().clone()
        recorded_next["fine_base_pos_a"] = kwargs["fine_base_pos_a"].detach().clone()
        return torch.zeros((3, 1, 1), dtype=torch.float32)

    decoder.agent_history_embedding = record_next_embedding
    decoder._rollout_from_cache_impl(
        rollout_cache=rollout_cache,
        agent_features=agent_features,
        map_feature=_empty_map_feature(),
        sampling_scheme=SimpleNamespace(noise_scale=0.0),
        rollout_steps_2hz=2,
    )

    assert recorded_next["fine_pos_a"].shape == (3, 1, 5, 2)
    assert recorded_next["fine_valid_mask"].all()
    step_offsets = recorded_next["fine_pos_a"][:, 0] - recorded_next["fine_base_pos_a"]
    expected_offsets = torch.tensor(
        [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [5.0, 0.0]],
        dtype=step_offsets.dtype,
    ).expand_as(step_offsets)
    torch.testing.assert_close(step_offsets, expected_offsets)


def test_old_motion_feature_checkpoint_fails_with_clear_message() -> None:
    model = SMARTFlow.__new__(SMARTFlow)
    object.__setattr__(
        model,
        "state_dict",
        lambda: {
            "encoder.agent_encoder.fine_point_emb.freqs.weight": torch.zeros((5, 4)),
            "encoder.agent_encoder.r_a2a_emb.freqs.weight": torch.zeros((3, 4)),
        },
    )
    checkpoint = {
        "state_dict": {
            "encoder.agent_encoder.x_a_emb.freqs.weight": torch.zeros((3, 4)),
            "encoder.agent_encoder.r_a2a_emb.freqs.weight": torch.zeros((3, 4)),
        }
    }

    with pytest.raises(RuntimeError, match="expects fine 10Hz history"):
        model._assert_motion_missingness_checkpoint_compatible(checkpoint)
