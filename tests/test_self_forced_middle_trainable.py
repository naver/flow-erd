# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import torch.nn as nn

from src.models.self_forced_middle_trainable import (
    apply_self_forced_middle_trainable,
    collect_trainable_parameter_names,
)


class DummyAgentEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.agent_history_embedding = nn.Linear(4, 4)
        self.t_attn_layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
        self.pt2a_attn_layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
        self.a2a_attn_layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
        self.flow_decoder = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))


class DummySMARTFlowDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.map_encoder = nn.Linear(4, 4)
        self.agent_encoder = DummyAgentEncoder()


def test_self_forced_trainability_is_fixed_to_middle() -> None:
    model = DummySMARTFlowDecoder()
    summary = apply_self_forced_middle_trainable(model)
    names = collect_trainable_parameter_names(model)

    assert summary["trainable_parameters"] > 0
    assert summary["frozen_parameters"] > 0
    assert any(name.startswith("agent_encoder.flow_decoder") for name in names)
    assert any(name.startswith("agent_encoder.t_attn_layers.1") for name in names)
    assert any(name.startswith("agent_encoder.pt2a_attn_layers.1") for name in names)
    assert any(name.startswith("agent_encoder.a2a_attn_layers.1") for name in names)
    assert not any(name.startswith("agent_encoder.t_attn_layers.0") for name in names)
    assert not any(name.startswith("agent_encoder.agent_history_embedding") for name in names)
    assert not any(name.startswith("map_encoder") for name in names)
