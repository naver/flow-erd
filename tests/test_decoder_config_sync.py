# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from types import SimpleNamespace

from src.controls.kinematics import build_control_consumer_config


def test_control_consumers_use_model_level_no_slip_ratios() -> None:
    model_config = SimpleNamespace(
        control_vehicle_no_slip_point_ratio=0.25,
        control_cyclist_no_slip_point_ratio=0.05,
    )

    token_processor_config = build_control_consumer_config(
        {"map_token_file": "map_tokens.pkl"},
        model_config,
    )
    decoder_config = build_control_consumer_config(
        {"hidden_dim": 128},
        model_config,
    )

    assert token_processor_config["control_vehicle_no_slip_point_ratio"] == 0.25
    assert token_processor_config["control_cyclist_no_slip_point_ratio"] == 0.05
    assert decoder_config["control_vehicle_no_slip_point_ratio"] == 0.25
    assert decoder_config["control_cyclist_no_slip_point_ratio"] == 0.05
