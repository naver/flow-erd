# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Exercise vehicle validity using real CPU WOSAC geometry and batch packing."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch

pytest.importorskip("torchmetrics")
pytest.importorskip("tensorflow")
pytest.importorskip("waymo_open_dataset")

from waymo_open_dataset.protos import scenario_pb2

import src.metrics.sim_agents_metrics as sim_metrics
from src.metrics import wosac_scorer


def _scene(
    *,
    positions: tuple[tuple[float, float], ...] = ((0.0, 0.0), (30.0, 0.0), (60.0, 0.0)),
    types: tuple[int, ...] = (1, 2, 3),
    ids: tuple[int, ...] = (101, 202, 303),
    name: str = "synthetic-scene",
) -> dict:
    """A straight, ten-metre road with actual Waymo road-edge tensorization."""
    assert len(positions) == len(types) == len(ids)
    scenario = scenario_pb2.Scenario(scenario_id=name, current_time_index=10)
    for object_id, object_type, (x, y) in zip(ids, types, positions):
        track = scenario.tracks.add(id=object_id, object_type=object_type)
        for _ in range(91):
            track.states.add(
                center_x=x,
                center_y=y,
                center_z=0.75,
                length=4.0,
                width=2.0,
                height=1.5,
                heading=0.0,
                valid=True,
            )
    # Road interior is to the left of each directed boundary.
    for start, end in (
        ((-1000.0, -5.0), (1000.0, -5.0)),
        ((1000.0, 5.0), (-1000.0, 5.0)),
    ):
        edge = scenario.map_features.add().road_edge
        edge.polyline.add(x=start[0], y=start[1], z=0.0)
        edge.polyline.add(x=end[0], y=end[1], z=0.0)
    object_id, states, valid, object_type = wosac_scorer._extract_tracks(
        scenario, list(ids), device=torch.device("cpu")
    )
    return {
        "scenario_id": name,
        "object_id": object_id,
        "evaluated_object_id": object_id.clone(),
        "logged_states": states,
        "logged_valid": valid,
        "object_type": object_type,
        "current_time_index": 10,
        **wosac_scorer._extract_road_segments(scenario, device=torch.device("cpu")),
        **wosac_scorer._extract_lanes_and_signals(scenario, device=torch.device("cpu")),
    }


def _bundle(gt: dict, rollouts: int = 2) -> dict[str, torch.Tensor]:
    logged = gt["logged_states"][:, 11:91]
    future = torch.cat((logged[..., :3], logged[..., 6:7]), dim=-1)
    return {
        "agent_id": gt["object_id"].clone(),
        "simulated_states": future.unsqueeze(0).repeat(rollouts, 1, 1, 1),
    }


def _one_vehicle(y: float = 0.0) -> dict:
    return _scene(positions=((0.0, y),), types=(1,), ids=(101,))


def _copy_tensor_fields(values: dict) -> dict[str, torch.Tensor]:
    return {
        key: value.clone()
        for key, value in values.items()
        if isinstance(value, torch.Tensor)
    }


def _assert_tensor_fields_unchanged(
    values: dict, original: dict[str, torch.Tensor]
) -> None:
    for key, expected in original.items():
        torch.testing.assert_close(values[key], expected, rtol=0.0, atol=0.0)


def test_vehicle_collision_keeps_pedestrians_and_cyclists_as_neighbors() -> None:
    gt = _scene()
    bundle = _bundle(gt, rollouts=3)
    bundle["simulated_states"][1, 1, :, 0] = 0.0
    bundle["simulated_states"][2, 2, :, 0] = 0.0

    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)

    assert result["validity_known"].tolist() == [True, True, True]
    assert result["collision"].tolist() == [
        [False, False, False],
        [True, False, False],
        [True, False, False],
    ]
    assert result["valid_rollouts"].tolist() == [
        [True, True, True],
        [False, True, True],
        [False, True, True],
    ]
    assert not result["offroad_status_flip"].any()


@pytest.mark.parametrize("future_step", [0, 79])
def test_vehicle_collision_includes_first_and_last_future_step(
    future_step: int,
) -> None:
    gt = _scene(positions=((0.0, 0.0), (30.0, 0.0)), types=(1, 2), ids=(101, 202))
    bundle = _bundle(gt, rollouts=1)
    bundle["simulated_states"][0, 1, future_step, 0] = 0.0

    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)

    assert result["collision"].tolist() == [[True, False]]
    assert result["valid_rollouts"].tolist() == [[False, True]]


def test_vehicle_collision_ignores_query_steps_without_logged_validity() -> None:
    gt = _scene(positions=((0.0, 0.0), (30.0, 0.0)), types=(1, 2), ids=(101, 202))
    gt["logged_valid"][0, 13] = False
    bundle = _bundle(gt, rollouts=1)
    bundle["simulated_states"][0, 1, 2, 0] = 0.0

    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)

    assert not result["collision"].any()
    assert result["valid_rollouts"].all()


def test_collision_population_is_not_restricted_to_evaluated_tracks() -> None:
    gt = _scene(positions=((0.0, 0.0), (30.0, 0.0)), types=(1, 1), ids=(101, 202))
    gt["evaluated_object_id"] = torch.tensor([101])
    bundle = _bundle(gt, rollouts=1)
    bundle["simulated_states"][0, 1, :, 0] = 0.0
    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)
    assert result["collision"].tolist() == [[True, True]]
    assert result["valid_rollouts"].tolist() == [[False, False]]


def test_collision_query_chunk_boundary_keeps_all_vehicle_rows() -> None:
    count = 33
    gt = _scene(
        positions=tuple((float(index * 10), 0.0) for index in range(count)),
        types=(1,) * count,
        ids=tuple(range(100, 100 + count)),
    )
    bundle = _bundle(gt, rollouts=1)
    bundle["simulated_states"][0, -1, :, 0] = 0.0
    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)
    expected = torch.zeros((1, count), dtype=torch.bool)
    expected[0, 0] = True
    expected[0, -1] = True
    assert torch.equal(result["collision"], expected)
    assert torch.equal(result["valid_rollouts"], ~expected)


@pytest.mark.parametrize(
    ("initial_y", "future_y", "expected_flip"),
    [
        (0.0, 0.0, False),
        (7.0, 7.0, False),
        (0.0, 7.0, True),
        (7.0, 0.0, True),
        (0.0, 4.0, False),
        (0.0, 4.1, True),
    ],
)
def test_vehicle_road_gate_uses_status_change_not_absolute_offroad(
    initial_y: float, future_y: float, expected_flip: bool
) -> None:
    gt = _one_vehicle(initial_y)
    bundle = _bundle(gt, rollouts=1)
    bundle["simulated_states"][..., 1] = future_y

    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)

    assert not result["collision"].any()
    assert result["offroad_status_flip"].tolist() == [[expected_flip]]
    assert result["valid_rollouts"].tolist() == [[not expected_flip]]


def test_road_gate_keeps_original_adjacency_across_missing_logged_steps() -> None:
    gt = _one_vehicle()
    bundle = _bundle(gt, rollouts=1)
    bundle["simulated_states"][0, 0, 1:, 1] = 7.0
    # Status changes from on-road at t=11 to off-road at t=12. The t=12
    # annotation is absent: neither 11->12 nor 12->13 is a valid adjacent pair.
    gt["logged_valid"][0, 12] = False

    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)

    assert result["validity_known"].tolist() == [True]
    assert not result["offroad_status_flip"].any()
    assert result["valid_rollouts"].all()


def test_last_future_road_transition_is_counted() -> None:
    gt = _one_vehicle()
    bundle = _bundle(gt, rollouts=1)
    bundle["simulated_states"][0, 0, -1, 1] = 7.0
    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)
    assert result["offroad_status_flip"].tolist() == [[True]]


def test_future_logged_box_size_does_not_replace_frozen_current_size() -> None:
    gt = _one_vehicle()
    gt["logged_states"][0, 11:, 4] = 100.0
    result = wosac_scorer.compute_vehicle_rollout_validity(gt, _bundle(gt, 1))
    assert result["valid_rollouts"].tolist() == [[True]]
    assert not result["offroad_status_flip"].any()


def test_nonvehicles_are_not_gated_by_collision_or_road_status() -> None:
    gt = _scene(positions=((0.0, 7.0), (0.0, 7.0)), types=(2, 3), ids=(202, 303))
    bundle = _bundle(gt)
    bundle["simulated_states"][..., 1] = 0.0
    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)
    assert result["validity_known"].all()
    assert result["valid_rollouts"].all()
    assert not result["collision"].any()
    assert not result["offroad_status_flip"].any()


def test_missing_current_valid_neighbor_marks_the_entire_population_unknown() -> None:
    gt = _scene()
    bundle = _bundle(gt)
    bundle["agent_id"] = bundle["agent_id"][[0, 2]]
    bundle["simulated_states"] = bundle["simulated_states"][:, [0, 2]]
    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)
    assert not result["validity_known"].any()
    assert not result["valid_rollouts"].any()


def test_current_invalid_track_is_unknown_and_not_a_collision_neighbor() -> None:
    gt = _scene(positions=((0.0, 0.0), (0.0, 0.0)), types=(1, 1), ids=(101, 202))
    gt["logged_valid"][1, 10] = False
    bundle = _bundle(gt)
    # Its absence is allowed because it is not in the current-valid population.
    bundle["agent_id"] = bundle["agent_id"][:1]
    bundle["simulated_states"] = bundle["simulated_states"][:, :1]
    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)
    assert result["validity_known"].tolist() == [True, False]
    assert result["valid_rollouts"].tolist() == [[True, False], [True, False]]
    assert not result["collision"].any()


def test_helper_aligns_prediction_ids_without_mutating_inputs_or_rng() -> None:
    gt = _scene()
    bundle = _bundle(gt)
    bundle["simulated_states"][1, 1, :, 0] = 0.0
    order = torch.tensor([2, 0, 1])
    bundle["agent_id"] = bundle["agent_id"][order].to(torch.int32)
    bundle["simulated_states"] = (
        bundle["simulated_states"][:, order].to(torch.float64).requires_grad_()
    )
    gt_before, bundle_before = _copy_tensor_fields(gt), _copy_tensor_fields(bundle)
    rng_before = torch.get_rng_state().clone()

    result = wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)

    assert result["object_id"].tolist() == [101, 202, 303]
    assert result["valid_rollouts"].tolist() == [
        [True, True, True],
        [False, True, True],
    ]
    for key in ("valid_rollouts", "validity_known", "collision", "offroad_status_flip"):
        assert result[key].dtype == torch.bool
        assert result[key].device.type == "cpu"
        assert not result[key].requires_grad
    assert torch.equal(torch.get_rng_state(), rng_before)
    _assert_tensor_fields_unchanged(gt, gt_before)
    _assert_tensor_fields_unchanged(bundle, bundle_before)
    assert bundle["simulated_states"].grad is None


@pytest.mark.parametrize(
    "mutation", ["rank", "channels", "steps", "agent_count", "duplicate_id"]
)
def test_helper_rejects_invalid_prediction_shape_or_duplicate_ids(
    mutation: str,
) -> None:
    gt = _scene()
    bundle = _bundle(gt)
    if mutation == "rank":
        bundle["simulated_states"] = bundle["simulated_states"][0]
    elif mutation == "channels":
        bundle["simulated_states"] = bundle["simulated_states"][..., :3]
    elif mutation == "steps":
        bundle["simulated_states"] = bundle["simulated_states"][:, :, :-1]
    elif mutation == "agent_count":
        bundle["agent_id"] = bundle["agent_id"][:-1]
    else:
        bundle["agent_id"][1] = bundle["agent_id"][0]
    with pytest.raises(ValueError):
        wosac_scorer.compute_vehicle_rollout_validity(gt, bundle)


def test_empty_rollout_population_preserves_output_contract() -> None:
    gt = _scene()
    result = wosac_scorer.compute_vehicle_rollout_validity(gt, _bundle(gt, rollouts=0))
    assert result["valid_rollouts"].shape == (0, 3)
    assert result["collision"].shape == (0, 3)
    assert result["offroad_status_flip"].shape == (0, 3)
    assert result["validity_known"].shape == (3,)
    assert not result["validity_known"].any()


def _wrapper_arguments(gt: dict, bundle: dict) -> dict:
    states = bundle["simulated_states"].permute(1, 0, 2, 3).contiguous()
    return {
        "ground_truth_files": [gt["scenario_id"]],
        "agent_ids": bundle["agent_id"],
        "scenario_of_agent": torch.zeros(states.shape[0], dtype=torch.long),
        "rollout_xy": states[..., :2],
        "rollout_z": states[..., 2],
        "rollout_heading": states[..., 3],
    }


def test_opt_in_validity_preserves_actual_rmm_state_inputs_and_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gt = _scene()
    bundle = _bundle(gt)
    bundle["simulated_states"][1, 1, :, 0] = 0.0
    arguments = _wrapper_arguments(gt, bundle)
    monkeypatch.setattr(sim_metrics, "_load_gt_scenario_for_device", lambda **_: gt)
    regular = sim_metrics.SimAgentsMetrics("test")
    extended = sim_metrics.SimAgentsMetrics("test")
    inputs_before = _copy_tensor_fields(arguments)
    rng_before = torch.get_rng_state().clone()
    checkpoint_before = extended.state_dict()

    assert regular.update_from_prediction_tensors(**arguments) is None
    result = extended.update_from_prediction_tensors(
        **arguments, return_vehicle_validity=True
    )

    torch.testing.assert_close(
        regular.get_state_tensor(torch.device("cpu")),
        extended.get_state_tensor(torch.device("cpu")),
        rtol=0.0,
        atol=0.0,
    )
    regular_result, extended_result = regular.compute(), extended.compute()
    assert regular_result.keys() == extended_result.keys()
    for key in regular_result:
        torch.testing.assert_close(
            regular_result[key], extended_result[key], rtol=0.0, atol=0.0
        )
        assert torch.isfinite(extended_result[key])
    assert result is not None
    assert result["agent_rollout_valid_mask"].tolist() == [
        [True, False],
        [True, True],
        [True, True],
    ]
    assert result["agent_validity_known"].tolist() == [True, True, True]
    assert extended.state_dict().keys() == checkpoint_before.keys()
    assert torch.equal(torch.get_rng_state(), rng_before)
    _assert_tensor_fields_unchanged(arguments, inputs_before)


def test_opt_in_wrapper_aligns_interleaved_scenes_and_reversed_gt_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _scene(
        positions=((30.0, 0.0), (0.0, 0.0)), types=(1, 1), ids=(102, 101), name="first"
    )
    second = _scene(
        positions=((30.0, 0.0), (0.0, 0.0)), types=(1, 1), ids=(202, 201), name="second"
    )
    scenes = {"first": first, "second": second}
    monkeypatch.setattr(
        sim_metrics,
        "_load_gt_scenario_for_device",
        lambda scenario_file, **_: scenes[scenario_file],
    )
    monkeypatch.setattr(
        wosac_scorer,
        "compute_scenario_metrics_for_bundle",
        lambda **_: {"metametric": 0.75},
    )
    xy = torch.zeros((4, 2, 80, 2))
    xy[2, 0, :, 0] = 30.0
    xy[3, 1, :, 0] = 30.0
    metric = sim_metrics.SimAgentsMetrics("test")
    result = metric.update_from_prediction_tensors(
        ground_truth_files=["first", "second"],
        agent_ids=torch.tensor([101, 201, 102, 202]),
        scenario_of_agent=torch.tensor([0, 1, 0, 1]),
        rollout_xy=xy,
        rollout_z=torch.full((4, 2, 80), 0.75),
        rollout_heading=torch.zeros((4, 2, 80)),
        return_vehicle_validity=True,
    )
    assert result is not None
    assert result["agent_rollout_valid_mask"].tolist() == [
        [True, False],
        [False, True],
        [True, False],
        [False, True],
    ]
    assert result["agent_validity_known"].all()
    assert metric._scored_scenario_count.item() == 2.0
    assert metric.metametric.item() == 1.5


def test_default_wrapper_does_not_call_vehicle_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_gate(*_args, **_kwargs):
        raise AssertionError("Default WOSAC scoring must not collect vehicle validity.")

    monkeypatch.setattr(
        wosac_scorer, "compute_vehicle_rollout_validity", unexpected_gate
    )
    monkeypatch.setattr(
        sim_metrics,
        "_compute_scenario_metrics_from_arrays",
        lambda **_: sim_metrics.sim_agents_metrics_pb2.SimAgentMetrics(metametric=0.5),
    )
    gt = _one_vehicle()
    metric = sim_metrics.SimAgentsMetrics("test")
    assert (
        metric.update_from_prediction_tensors(**_wrapper_arguments(gt, _bundle(gt)))
        is None
    )
    assert metric._scored_scenario_count.item() == 1.0
    assert metric.metametric.item() == 0.5


def test_wrapper_empty_batch_returns_empty_bool_contract() -> None:
    metric = sim_metrics.SimAgentsMetrics("test")
    result = metric.update_from_prediction_tensors(
        ground_truth_files=[],
        agent_ids=torch.empty(0, dtype=torch.long),
        scenario_of_agent=torch.empty(0, dtype=torch.long),
        rollout_xy=torch.empty((0, 2, 80, 2)),
        rollout_z=torch.empty((0, 2, 80)),
        rollout_heading=torch.empty((0, 2, 80)),
        return_vehicle_validity=True,
    )
    assert result is not None
    assert result["agent_rollout_valid_mask"].shape == (0, 2)
    assert result["agent_validity_known"].shape == (0,)
    assert result["agent_rollout_valid_mask"].dtype == torch.bool
    assert result["agent_validity_known"].dtype == torch.bool
    assert metric._scored_scenario_count.item() == 0.0


def test_wrapper_preserves_unknown_rows_in_input_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gt = _one_vehicle()
    monkeypatch.setattr(sim_metrics, "_load_gt_scenario_for_device", lambda **_: gt)
    monkeypatch.setattr(
        wosac_scorer,
        "compute_scenario_metrics_for_bundle",
        lambda **_: {"metametric": 0.5},
    )
    metric = sim_metrics.SimAgentsMetrics("test")
    xy = torch.zeros((2, 2, 80, 2))
    xy[0, ..., 0] = 50.0
    result = metric.update_from_prediction_tensors(
        ground_truth_files=["synthetic-scene"],
        agent_ids=torch.tensor([999, 101]),
        scenario_of_agent=torch.tensor([0, 0]),
        rollout_xy=xy,
        rollout_z=torch.full((2, 2, 80), 0.75),
        rollout_heading=torch.zeros((2, 2, 80)),
        return_vehicle_validity=True,
    )
    assert result is not None
    assert result["agent_validity_known"].tolist() == [False, True]
    assert result["agent_rollout_valid_mask"].tolist() == [[False, False], [True, True]]


def _distributed_metric_worker(
    rank: int,
    rendezvous: str,
    empty_second_rank: bool,
    both_empty: bool,
    include_gt: bool,
) -> None:
    """Both ranks assert the same globally synchronized numerical oracle."""
    import torch.distributed as distributed

    from src.metrics.wosac_distribution_metrics import WOSACDistributionMetrics

    torch.set_num_threads(1)
    distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        metric = WOSACDistributionMetrics("ddp", type_scale=[1.0, 1.0, 1.0])
        local_empty = both_empty or (rank == 1 and empty_second_rank)
        if local_empty:
            metric.update(
                pred_traj=torch.empty((0, 3, 2, 2)),
                agent_type=torch.empty(0, dtype=torch.long),
                agent_batch=torch.empty(0, dtype=torch.long),
                agent_rollout_valid_mask=torch.empty((0, 3), dtype=torch.bool),
                agent_validity_known=torch.empty(0, dtype=torch.bool),
            )
        else:
            x = [0.0, 2.0, 4.0] if rank == 0 else [0.0, 6.0, 6.0]
            prediction = torch.zeros((1, 3, 2, 2))
            prediction[0, :, :, 0] = torch.tensor(x).unsqueeze(-1)
            arguments = dict(
                pred_traj=prediction,
                agent_type=torch.tensor([0]),
                agent_batch=torch.tensor([0]),
                agent_rollout_valid_mask=torch.tensor([[True, True, False]]),
                agent_validity_known=torch.tensor([rank == 0]),
            )
            if include_gt:
                arguments.update(
                    gt_traj=torch.zeros((1, 2, 2)),
                    gt_valid_mask=torch.ones((1, 2), dtype=torch.bool),
                    current_pos=torch.zeros((1, 2)),
                )
            metric.update(**arguments)
        result = metric.compute()
        if both_empty:
            assert result == {}
        else:
            expected_cpd = 8.0 / 3.0 if empty_second_rank else 10.0 / 3.0
            expected_coverage = 1.0 if empty_second_rank else 0.5
            expected = {
                "ddp/WOSAC-CPD/value": expected_cpd,
                "ddp/WOSAC-V-CPD/value": 2.0 / 3.0,
                "ddp/WOSAC-V-CPD/CPD_reference": 8.0 / 3.0,
                "ddp/WOSAC-V-CPD/scenario_count": 1.0,
                "ddp/WOSAC-V-CPD/scenario_coverage": expected_coverage,
            }
            if include_gt:
                # Validation supplies GT uniformly across workers. Average
                # scene CES: (2 - 8/9 + 4 - 12/9) / 2 = 17/9.
                expected["ddp/WOSAC-CES/value"] = 17.0 / 9.0
            for key, value in expected.items():
                torch.testing.assert_close(
                    result[key], torch.tensor(value), rtol=1e-6, atol=1e-6
                )

        # Synchronization must restore each worker's local, unsynchronized
        # state. Repeated compute must not duplicate scenes or apply another gate.
        assert isinstance(metric.pair_sq_by_type, list)
        assert len(metric.pair_sq_by_type) == (0 if local_empty else 1)
        repeated = metric.compute()
        assert repeated.keys() == result.keys()
        for key in result:
            torch.testing.assert_close(repeated[key], result[key], rtol=0.0, atol=0.0)
        metric.reset()
        assert metric.pair_sq_by_type == []
        assert metric.vcpd_pair_sq_by_type == []
        assert metric.vcpd_known == []
        assert metric.compute() == {}

        # A new evaluation after reset must contain only this fresh population.
        fresh = torch.zeros((1, 3, 2, 2))
        fresh[0, :, :, 0] = torch.tensor([0.0, 1.0, 2.0]).unsqueeze(-1)
        metric.update(
            pred_traj=fresh,
            agent_type=torch.tensor([0]),
            agent_batch=torch.tensor([0]),
            agent_rollout_valid_mask=torch.ones((1, 3), dtype=torch.bool),
            agent_validity_known=torch.tensor([True]),
        )
        after_reset = metric.compute()
        torch.testing.assert_close(
            after_reset["ddp/WOSAC-CPD/value"], torch.tensor(4.0 / 3.0)
        )
        torch.testing.assert_close(
            after_reset["ddp/WOSAC-V-CPD/value"], torch.tensor(4.0 / 3.0)
        )
        assert after_reset["ddp/WOSAC-V-CPD/scenario_count"].item() == 2.0
        assert after_reset["ddp/WOSAC-V-CPD/scenario_coverage"].item() == 1.0
    finally:
        distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires the CPU Gloo distributed backend",
)
@pytest.mark.parametrize(
    ("empty_second_rank", "both_empty", "include_gt"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ],
    ids=["unknown-rank", "empty-rank", "both-empty", "both-gt-ranks"],
)
def test_vcpd_distributed_state_handles_unknown_and_empty_rank(
    tmp_path: Path, empty_second_rank: bool, both_empty: bool, include_gt: bool
) -> None:
    torch.multiprocessing.spawn(
        _distributed_metric_worker,
        args=(str(tmp_path / "rendezvous"), empty_second_rank, both_empty, include_gt),
        nprocs=2,
        join=True,
    )
