# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from types import SimpleNamespace

import torch
import torch.nn as nn

from src.models.flow_agent_decoder import SMARTFlowAgentDecoder


def _minimal_decoder(flow_state_dim: int = 3) -> SMARTFlowAgentDecoder:
    decoder = SMARTFlowAgentDecoder.__new__(SMARTFlowAgentDecoder)
    nn.Module.__init__(decoder)
    decoder.flow_state_dim = flow_state_dim
    return decoder


def test_rollout_noise_tape_uses_fixed_per_scenario_seeded_gaussian_noise() -> None:
    decoder = _minimal_decoder()
    seeds = torch.tensor([101, 202], dtype=torch.long)
    signs = torch.tensor([1.0, -1.0])
    agent_batch = torch.tensor([0, 0, 1], dtype=torch.long)

    actual = decoder._build_rollout_noise_tape(
        num_agent=3,
        tape_steps=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        sampling_scheme=SimpleNamespace(noise_scale=0.75),
        scenario_sampling_seeds=seeds,
        scenario_sampling_signs=signs,
        agent_batch=agent_batch,
    )

    expected = torch.empty_like(actual)
    expected[:2] = torch.randn(
        (2, 4, 3), generator=torch.Generator().manual_seed(101)
    )
    expected[2:] = -torch.randn(
        (1, 4, 3), generator=torch.Generator().manual_seed(202)
    )
    expected.mul_(0.75)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
