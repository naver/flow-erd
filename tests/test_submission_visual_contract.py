# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import socket
import tarfile
import threading
from pathlib import Path

import numpy as np
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2, sim_agents_submission_pb2

import src.metrics.sim_agents_submission as submission_module
from src.metrics.sim_agents_submission import SimAgentsSubmission
from src.waymo.visualization import (
    VisWaymo,
    get_agent_features,
    get_map_features,
    get_traffic_light_features,
)


def _point(container, x: float, y: float) -> None:
    point = container.add()
    point.x = x
    point.y = y


def _scenario() -> scenario_pb2.Scenario:
    scenario = scenario_pb2.Scenario(scenario_id="contract")
    scenario.sdc_track_index = 0
    for agent_index in range(2):
        track = scenario.tracks.add(id=100 + agent_index, object_type=agent_index + 1)
        for step in range(3):
            state = track.states.add(
                valid=True,
                center_x=agent_index * 3.0 + step,
                center_y=float(agent_index),
                heading=0.1 * step,
                length=4.0,
                width=2.0,
                height=1.5,
            )
            state.center_z = 0.0

    lane = scenario.map_features.add(id=10)
    lane.lane.type = 2
    for x, y in [(-5, 0), (0, 0), (5, 1)]:
        _point(lane.lane.polyline, x, y)
    stop = scenario.map_features.add(id=11)
    stop.stop_sign.lane.append(10)
    road_line = scenario.map_features.add(id=12)
    road_line.road_line.type = 4
    for x, y in [(-5, -2), (0, -2), (5, -1)]:
        _point(road_line.road_line.polyline, x, y)
    crosswalk = scenario.map_features.add(id=13)
    for x, y in [(-2, 2), (2, 2), (2, 3), (-2, 3)]:
        _point(crosswalk.crosswalk.polygon, x, y)

    first_signal = scenario.dynamic_map_states.add()
    first_signal.lane_states.add(lane=10, state=4)
    second_signal = scenario.dynamic_map_states.add()
    second_signal.lane_states.add(lane=10, state=6)
    return scenario


def _inactive_submission(tmp_path: Path) -> SimAgentsSubmission:
    metric = SimAgentsSubmission(False, "", [], "", "", "", "")
    metric.buffer_scenario_rollouts = []
    metric.submission_scenario_id = set()
    metric.submission_dir = tmp_path
    metric.submission_dir.mkdir(parents=True, exist_ok=True)
    metric.i_file = 0
    metric.account_name = "account"
    metric.method_name = "method"
    metric.authors = ["author"]
    metric.affiliation = "affiliation"
    metric.description = "description"
    metric.method_link = "https://example.invalid"
    return metric


def test_waymo_feature_extraction_contract() -> None:
    scenario = _scenario()
    valid, xy, yaw, size, role, agent_id = get_agent_features(scenario, 1)
    map_xyz, map_id, map_type = get_map_features(scenario.map_features)
    signal_state, signal_lane = get_traffic_light_features(scenario.dynamic_map_states)

    assert valid.shape == (2, 3)
    assert xy.shape == (2, 3, 2)
    assert yaw.shape == (2, 3, 1)
    assert size.shape == (2, 3)
    assert role[:, 0].tolist() == [True, False]
    assert agent_id.tolist() == [100, 101]
    assert map_id.tolist() == [10, 12, 13, 13, 13, 13]
    assert map_type.tolist() == [2, 12, 9, 9, 9, 9]
    assert len(map_xyz) == 6
    assert [states.tolist() for states in signal_state] == [[1], [3]]
    assert [lanes.tolist() for lanes in signal_lane] == [[10], [10]]


def test_vehicle_box_and_pixel_contract() -> None:
    valid = np.array([True, False])
    position = np.array([[3.0, -2.0], [0.0, 0.0]])
    yaw = np.zeros((2, 1))
    size = np.array([[4.0, 2.0, 1.5], [1.0, 1.0, 1.0]])

    corners = VisWaymo._get_agent_bbox(valid, position, yaw, size)
    np.testing.assert_array_equal(
        corners,
        np.array([[[1.0, -3.0], [5.0, -3.0], [5.0, -1.0], [1.0, -1.0]]]),
    )
    renderer = VisWaymo.__new__(VisWaymo)
    renderer.px_per_m = 2.0
    renderer.top_left_px = np.array([-10.0, -20.0], dtype=np.float32)
    np.testing.assert_array_equal(
        renderer._to_pixel(np.array([[3.0, -2.0]])),
        np.array([[16, 24]], dtype=np.int32),
    )


def test_renderer_builds_map_and_agent_frames(tmp_path: Path) -> None:
    tfrecord = tmp_path / "scenario.tfrecord"
    with tf.io.TFRecordWriter(tfrecord.as_posix()) as writer:
        writer.write(_scenario().SerializeToString())

    renderer = VisWaymo(
        tfrecord.as_posix(),
        tmp_path / "frames",
        px_per_m=3.0,
        n_step=4,
        step_current=1,
        store_map_frames=True,
        tl_freeze_last=True,
    )

    assert len(renderer.im_map_frames) == 4
    assert len(renderer.im_gt_blended) == 4
    assert renderer.im_gt_blended[0].dtype == np.uint8
    assert renderer.im_gt_blended[0].shape[-1] == 3
    assert np.any(renderer.im_gt_blended[0])


def test_submission_deduplicates_and_splits_at_301(tmp_path: Path) -> None:
    metric = _inactive_submission(tmp_path)
    rollouts = [
        sim_agents_submission_pb2.ScenarioRollouts(scenario_id=f"scene_{index:04d}")
        for index in range(302)
    ]
    metric.aggregate_rollouts([*rollouts, rollouts[0]])
    metric._save_shard()

    shards = sorted(tmp_path.glob("*.binproto"))
    assert [path.name for path in shards] == [
        "submission-rank00-00000.binproto",
        "submission-rank00-00001.binproto",
    ]
    messages = []
    for shard in shards:
        message = sim_agents_submission_pb2.SimAgentsChallengeSubmission()
        message.ParseFromString(shard.read_bytes())
        messages.append(message)
    assert [len(message.scenario_rollouts) for message in messages] == [301, 1]
    assert messages[0].unique_method_name == "method"
    assert messages[0].acknowledge_complies_with_closed_loop_requirement


def test_submission_archive_member_names(tmp_path: Path, monkeypatch) -> None:
    metric = _inactive_submission(tmp_path / "shards")
    sources = []
    for index in range(2):
        source = metric.submission_dir / f"source-{index}.binproto"
        source.write_bytes(f"payload-{index}".encode())
        sources.append(source)

    monkeypatch.setattr(submission_module.shutil, "which", lambda _: None)
    archive = tmp_path / "submission.tar.gz"
    metric._save_submission_archive(sources, archive.as_posix(), 1)
    with tarfile.open(archive, "r:gz") as bundle:
        assert bundle.getnames() == [
            "submission.binproto-00000-of-00002",
            "submission.binproto-00001-of-00002",
        ]
        assert [bundle.extractfile(name).read() for name in bundle.getnames()] == [
            b"payload-0",
            b"payload-1",
        ]


def test_submission_socket_transfer_round_trip(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target"
    source_dir.mkdir()
    target_dir.mkdir()
    sources = []
    for index in range(3):
        path = source_dir / f"rank-{index}.binproto"
        path.write_bytes(bytes(range(index * 11, index * 11 + 11)))
        sources.append(path)

    sender, receiver = socket.socketpair()
    thread = threading.Thread(
        target=SimAgentsSubmission._send_one_rank_shards,
        args=(sender, sources),
    )
    thread.start()
    try:
        SimAgentsSubmission._receive_one_rank_shards(receiver, target_dir)
    finally:
        receiver.close()
    thread.join()
    sender.close()
    assert [path.read_bytes() for path in sorted(target_dir.iterdir())] == [
        path.read_bytes() for path in sources
    ]
