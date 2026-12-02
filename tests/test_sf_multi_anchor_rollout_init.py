# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import torch

from src.tokens.flow_token_processor import (
    FLOW_TRAIN_ANCHOR_COUNT,
    FlowTokenProcessor,
)


def _build_processor() -> FlowTokenProcessor:
    """Builds a processor that tests only the anchor rollout init helper without reading token files."""
    processor = FlowTokenProcessor.__new__(FlowTokenProcessor)
    processor.training = False
    processor.shift = 5
    processor.flow_window_steps = 20
    return processor


def _build_raw_agent_series(
    num_agent: int = 3,
    num_step: int = 91,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    torch.manual_seed(0)
    pos = torch.randn(num_agent, num_step, 2)
    heading = torch.randn(num_agent, num_step)
    valid = torch.rand(num_agent, num_step) > 0.2
    position_3d = torch.cat([pos, torch.randn(num_agent, num_step, 1)], dim=-1)
    data = {"agent": {"position": position_3d}}
    return pos, heading, valid, data


def _anchor_raw_steps(shift: int = 5) -> list[int]:
    return [shift * (anchor_idx + 2) for anchor_idx in range(FLOW_TRAIN_ANCHOR_COUNT)]


def test_anchor_rollout_init_states_shapes() -> None:
    processor = _build_processor()
    pos, heading, valid, data = _build_raw_agent_series()
    states = processor._build_anchor_rollout_init_states(
        data=data,
        valid=valid,
        pos=pos,
        heading=heading,
        raw_current_steps=_anchor_raw_steps(),
    )
    num_agent = pos.shape[0]
    n_anchor = FLOW_TRAIN_ANCHOR_COUNT
    assert states["sf_anchor_fine_pos_pair"].shape == (num_agent, n_anchor, 2, 2)
    assert states["sf_anchor_fine_head_pair"].shape == (num_agent, n_anchor, 2)
    assert states["sf_anchor_fine_valid_pair"].shape == (num_agent, n_anchor, 2)
    assert states["sf_anchor_z"].shape == (num_agent, n_anchor)


def test_anchor0_matches_existing_rollout_init_fine_pair() -> None:
    """The anchor 0 slice must exactly match the existing anchor0-specific helper."""
    processor = _build_processor()
    pos, heading, valid, data = _build_raw_agent_series()
    states = processor._build_anchor_rollout_init_states(
        data=data,
        valid=valid,
        pos=pos,
        heading=heading,
        raw_current_steps=_anchor_raw_steps(),
    )
    (
        expected_pos_pair,
        expected_head_pair,
        expected_valid_pair,
    ) = processor._build_rollout_init_fine_pair(valid=valid, pos=pos, heading=heading)

    torch.testing.assert_close(states["sf_anchor_fine_pos_pair"][:, 0], expected_pos_pair)
    torch.testing.assert_close(states["sf_anchor_fine_head_pair"][:, 0], expected_head_pair)
    assert torch.equal(states["sf_anchor_fine_valid_pair"][:, 0], expected_valid_pair)


def test_anchor_k_matches_manual_raw_slice() -> None:
    """Anchor k's fine pair must equal raw steps ``5k+9..5k+10``."""
    processor = _build_processor()
    pos, heading, valid, data = _build_raw_agent_series()
    states = processor._build_anchor_rollout_init_states(
        data=data,
        valid=valid,
        pos=pos,
        heading=heading,
        raw_current_steps=_anchor_raw_steps(),
    )
    for anchor_idx in [1, 4, 12, 15]:
        raw_step = 5 * (anchor_idx + 2)
        torch.testing.assert_close(
            states["sf_anchor_fine_pos_pair"][:, anchor_idx],
            pos[:, raw_step - 1 : raw_step + 1],
        )
        torch.testing.assert_close(
            states["sf_anchor_fine_head_pair"][:, anchor_idx],
            heading[:, raw_step - 1 : raw_step + 1],
        )
        assert torch.equal(
            states["sf_anchor_fine_valid_pair"][:, anchor_idx],
            valid[:, raw_step - 1 : raw_step + 1],
        )
        torch.testing.assert_close(
            states["sf_anchor_z"][:, anchor_idx],
            data["agent"]["position"][:, raw_step, 2],
        )


def test_anchor_z_anchor0_matches_gt_z_raw_rule() -> None:
    """Anchor 0's z must follow the existing ``gt_z_raw`` rule (z at raw step 10)."""
    processor = _build_processor()
    pos, heading, valid, data = _build_raw_agent_series()
    states = processor._build_anchor_rollout_init_states(
        data=data,
        valid=valid,
        pos=pos,
        heading=heading,
        raw_current_steps=_anchor_raw_steps(),
    )
    torch.testing.assert_close(
        states["sf_anchor_z"][:, 0],
        data["agent"]["position"][:, 10, 2],
    )
