# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import os

import pytest
import torch
from waymo_open_dataset.protos import scenario_pb2

from src.metrics.sim_agents_metrics import (
    _load_waymo_sim_agents_2025_config,
    _prediction_arrays_to_fast_bundle,
)
from src.metrics.wosac_scorer import (
    _extract_lanes_and_signals,
    _extract_road_segments,
)


def test_prediction_tensors_are_packed_for_gpu_wosac() -> None:
    agent_id = torch.tensor([101, 202], dtype=torch.int64)
    pred_traj = torch.zeros((2, 3, 4, 2), dtype=torch.float32)
    pred_z = torch.ones((2, 3, 4), dtype=torch.float32)
    pred_head = torch.full((2, 3, 4), 0.5, dtype=torch.float32)

    bundle = _prediction_arrays_to_fast_bundle(
        agent_id=agent_id,
        pred_traj=pred_traj,
        pred_z=pred_z,
        pred_head=pred_head,
        device=torch.device("cpu"),
    )

    assert bundle["agent_id"].dtype == torch.int32
    assert tuple(bundle["simulated_states"].shape) == (3, 2, 4, 4)
    torch.testing.assert_close(bundle["simulated_states"][0, :, :, :2], pred_traj[:, 0])
    torch.testing.assert_close(bundle["simulated_states"][0, :, :, 2], pred_z[:, 0])
    torch.testing.assert_close(bundle["simulated_states"][0, :, :, 3], pred_head[:, 0])


def test_lane_tensorization_preserves_waymo_padding_boundary() -> None:
    scenario = scenario_pb2.Scenario()
    short_lane = scenario.map_features.add()
    short_lane.id = 101
    short_lane.lane.type = 2
    for x in (10.0, 11.0):
        short_lane.lane.polyline.add(x=x)

    long_lane = scenario.map_features.add()
    long_lane.id = 202
    long_lane.lane.type = 2
    for x in (20.0, 21.0, 22.0):
        long_lane.lane.polyline.add(x=x)

    extracted = _extract_lanes_and_signals(scenario, device=torch.device("cpu"))

    torch.testing.assert_close(
        extracted["lane_start"],
        torch.tensor(
            [
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [20.0, 0.0, 0.0],
                [21.0, 0.0, 0.0],
            ]
        ),
    )
    torch.testing.assert_close(
        extracted["lane_end"],
        torch.tensor(
            [
                [11.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [21.0, 0.0, 0.0],
                [22.0, 0.0, 0.0],
            ]
        ),
    )
    assert extracted["lane_segment_id"].tolist() == [101, 101, 202, 202]


def test_cyclic_road_adjacency_respects_waymo_padding_boundary() -> None:
    scenario = scenario_pb2.Scenario()
    short_cycle = scenario.map_features.add().road_edge
    for x, y in ((10.0, 0.0), (11.0, 0.0), (10.0, 0.0)):
        short_cycle.polyline.add(x=x, y=y)

    long_edge = scenario.map_features.add().road_edge
    for x in (20.0, 21.0, 22.0, 23.0):
        long_edge.polyline.add(x=x)

    extracted = _extract_road_segments(scenario, device=torch.device("cpu"))

    assert extracted["road_prior_valid"].tolist() == [
        False,
        True,
        True,
        True,
        True,
    ]
    assert extracted["road_next_valid"].tolist() == [
        True,
        False,
        True,
        True,
        True,
    ]


@pytest.mark.skipif(
    os.environ.get("FLOWERD_RUN_SLOW_WOSAC") != "1",
    reason="set FLOWERD_RUN_SLOW_WOSAC=1 to compare against Waymo official scorer",
)
def test_fast_wosac_matches_official_scorer_on_local_waymo_scenario() -> None:
    from tools.compare_fast_wosac_metric import _compare_scenario

    from tools.compare_fast_wosac_metric import _default_scenario_dir

    scenario_dir = _default_scenario_dir()
    scenario_paths = sorted(scenario_dir.glob("*.tfrecords"))
    if not scenario_paths:
        pytest.skip(f"no split validation TFRecords under {scenario_dir}")

    result = _compare_scenario(
        scenario_paths[0],
        config=_load_waymo_sim_agents_2025_config(),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        num_rollouts=32,
        perturb=True,
    )

    assert result["max_abs_error"] <= 1.0e-6
