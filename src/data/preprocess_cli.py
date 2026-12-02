# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# Derived from CAT-K (https://github.com/NVlabs/catk),
# NVIDIA Source Code License for CAT-K (licenses/NVIDIA_CATK_LICENSE):
# research or evaluation purposes only.
# Original CAT-K notice:
# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Build the model's scenario cache from raw Waymo Open Motion recordings.

One recording holds agent tracks, road geometry and traffic-signal states as
protocol buffers. This module reads those, turns each into the flat arrays the
model expects, and writes one pickle per scenario holding four entries:
``map_save`` and ``pt_token`` for the road, ``agent`` for the tracks, and
``scenario_id``.

Nothing here is learned and nothing is random, so two runs over the same input
produce byte-identical output. Where a value is interpolated it is interpolated
on the recording's own integer step grid, so a missing step is filled from its
neighbours rather than guessed.
"""

import pickle
from pathlib import Path
import multiprocessing
from functools import partial
from argparse import ArgumentParser
from typing import Any, Dict, Iterable, List, Optional

import torch
import numpy as np
from tqdm import tqdm
import pandas as pd
from scipy.interpolate import interp1d
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2

from src.controls.traffic_lights import validate_observed_current_raw_step
from src.data.continuous_agent_cache import (
    FLOW_CONTEXT_CACHE_KEYS,
    build_continuous_agent_cache_fields,
)
from src.data.map_preprocess import get_polylines_from_polygon, preprocess_map

# The road feature families the cache keeps, in the order their codes are
# assigned. A polygon's family is its index in this list.
_polygon_types = [
    "lane",
    "road_edge",
    "road_line",
    "crosswalk",
    "speed_bump",
    "driveway",
]
# Families given as a closed area rather than a line; their point code is fixed.
_surface_point_type = {
    "crosswalk": 9,
    "speed_bump": 10,
    "driveway": 11,
}
# Signal states the cache distinguishes, in the order their codes are assigned.
_polygon_light_type = [
    "NO_LANE_STATE",
    "LANE_STATE_UNKNOWN",
    "LANE_STATE_STOP",
    "LANE_STATE_GO",
    "LANE_STATE_CAUTION",
]

# Point codes for the line families. Waymo's own enum values are the keys.
_LANE_POINT_TYPE = {0: 1, 1: 0, 2: 1, 3: 3}
_ROAD_LINE_POINT_TYPE = {1: 6, 4: 6, 5: 6, 2: 7, 6: 7}
_ROAD_LINE_FALLBACK = 8
_ROAD_EDGE_CODE_OFFSET = 3
_STOP_SIGN_LANE_TYPE = 2
# A recording is 91 steps long: nine seconds at ten hertz, plus the first step.
_STEPS_PER_SCENARIO = 91
# Columns of one track state, in the order the recording stores them.
_POSITION_COLUMNS = slice(0, 3)
_SHAPE_COLUMNS = slice(3, 6)
_HEADING_COLUMN = 6
_VELOCITY_COLUMNS = slice(7, 9)
# Where each role sits in the three-wide role flag.
_ROLE_EGO, _ROLE_INTEREST, _ROLE_PREDICT = 0, 1, 2

# Waymo numbers the signal states; the cache keeps their names. Arrow and
# flashing variants are spelled out here and folded together further down.
_SIGNAL_STATE_NAMES = dict(
    enumerate(
        (
            "LANE_STATE_UNKNOWN",
            "LANE_STATE_ARROW_STOP",
            "LANE_STATE_ARROW_CAUTION",
            "LANE_STATE_ARROW_GO",
            "LANE_STATE_STOP",
            "LANE_STATE_CAUTION",
            "LANE_STATE_GO",
            "LANE_STATE_FLASHING_STOP",
            "LANE_STATE_FLASHING_CAUTION",
        )
    )
)
# Every signal name carrying one of these words collapses onto that one state.
_SIGNAL_STATE_GROUPS = ("STOP", "GO", "CAUTION", "UNKNOWN")


def ensure_continuous_agent_cache_fields(path: Path) -> None:
    """Atomically upgrade one existing SMART cache sample when needed."""

    with path.open("rb") as handle:
        data = pickle.load(handle)
    agent_data = data["agent"]
    if all(key in agent_data for key in FLOW_CONTEXT_CACHE_KEYS):
        return
    agent_data.update(build_continuous_agent_cache_fields(agent_data))
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        pickle.dump(data, handle)
    tmp_path.replace(path)


def get_agent_features(
    track_infos,
    split=None,
    *,
    num_steps: int,
    num_historical_steps: int,
) -> Dict[str, Any]:
    """Lay the tracks out on one dense grid, filling gaps by interpolation.

    Only tracks that exist at the last observed step are carried over, because
    the model is asked to continue from that step. A track that exists at more
    than one step is interpolated across its whole observed span, so a hole in
    the middle of a track is filled from the steps around it.
    """
    kept = [
        index
        for index in range(len(track_infos["object_id"]))
        if track_infos["valid"][index, num_historical_steps - 1]
    ]
    count = len(kept)

    # field -> (shape, dtype); everything starts empty and is filled per track.
    layout = (
        ("valid_mask", [count, num_steps], torch.bool),
        ("role", [count, 3], torch.bool),
        ("type", [count], torch.uint8),
        ("position", [count, num_steps, 3], torch.float32),
        ("heading", [count, num_steps], torch.float32),
        ("velocity", [count, num_steps, 2], torch.float32),
        ("shape", [count, 3], torch.float32),
    )
    out_dict: Dict[str, Any] = {name: torch.zeros(shape, dtype=kind)
                                for name, shape, kind in layout}
    out_dict["num_nodes"] = count
    # An unset identifier is -1, which no recording ever uses.
    out_dict["id"] = torch.zeros(count, dtype=torch.int64) - 1

    for slot, index in enumerate(kept):
        out_dict["role"][slot] = torch.from_numpy(track_infos["role"][index])
        out_dict["id"][slot] = track_infos["object_id"][index]
        out_dict["type"][slot] = track_infos["object_type"][index]

        observed = track_infos["valid"][index]
        states = track_infos["states"][index]
        out_dict["shape"][slot] = torch.from_numpy(
            states[:, _SHAPE_COLUMNS][observed].mean(axis=0)
        )

        steps = np.where(observed)[0]
        position = states[:, _POSITION_COLUMNS]
        velocity = states[:, _VELOCITY_COLUMNS]
        heading = states[:, _HEADING_COLUMN]
        if observed.sum() > 1:
            first, last = steps[0], steps[-1]
            span = np.arange(first, last + 1)
            span_slice = slice(first, last + 1)
            out_dict["valid_mask"][slot, span_slice] = True
            out_dict["position"][slot, span_slice] = torch.from_numpy(
                interp1d(steps, position[observed], axis=0)(span)
            )
            out_dict["velocity"][slot, span_slice] = torch.from_numpy(
                interp1d(steps, velocity[observed], axis=0)(span)
            )
            out_dict["heading"][slot, span_slice] = torch.from_numpy(
                interp1d(steps, np.unwrap(heading[observed], axis=0), axis=0)(span)
            )
        else:
            only = steps[0]
            out_dict["valid_mask"][slot, only] = True
            out_dict["position"][slot, only] = torch.from_numpy(position[only])
            out_dict["velocity"][slot, only] = torch.from_numpy(velocity[only])
            out_dict["heading"][slot, only] = torch.tensor(heading[only])

    return out_dict


def get_map_features(map_infos, tf_current_light, dim=2):
    """Flatten every road feature into one point list plus a polygon index."""
    polygon_ids = []
    for family in _polygon_types:
        polygon_ids.extend(seg["id"] for seg in map_infos[family])
    num_polygons = len(polygon_ids)

    blank = partial(torch.zeros, num_polygons, dtype=torch.uint8)
    polygon_type = blank()
    polygon_light_type = blank()
    unfilled: List[Optional[torch.Tensor]] = [None] * num_polygons
    point_position = list(unfilled)
    point_type = list(unfilled)

    for family in _polygon_types:
        for seg in map_infos[family]:
            slot = polygon_ids.index(seg["id"])
            first, last = seg["polyline_index"]
            centerline = torch.from_numpy(map_infos["all_polylines"][first:last]).float()
            polygon_type[slot] = _polygon_types.index(family)
            # The last point closes the run and starts no segment of its own.
            point_position[slot] = centerline[:-1, :dim]
            point_type[slot] = torch.full(
                (centerline.shape[0] - 1,), seg["type"], dtype=torch.uint8
            )
            if family == "lane":
                lit = tf_current_light[tf_current_light["lane_id"] == seg["id"]]
                if len(lit) != 0:
                    shown = lit["state"].item()
                    polygon_light_type[slot] = _polygon_light_type.index(shown)

    num_points = torch.tensor(
        [point.size(0) for point in point_position], dtype=torch.long
    )
    # Row one walks every point once; row two says which polygon owns it.
    owner = torch.arange(num_polygons, dtype=torch.long)
    point_to_polygon_edge_index = torch.stack(
        [
            torch.arange(int(num_points.sum()), dtype=torch.long),
            owner.repeat_interleave(num_points),
        ],
        dim=0,
    )

    empty = len(num_points) == 0
    map_data = {
        "map_polygon": {
            "num_nodes": num_polygons,
            "type": polygon_type,
            "light_type": polygon_light_type,
        },
        "map_point": {
            "num_nodes": 0 if empty else num_points.sum().item(),
            "position": (
                torch.tensor([], dtype=torch.float)
                if empty
                else torch.cat(point_position, dim=0)
            ),
            "type": (
                torch.tensor([], dtype=torch.uint8)
                if empty
                else torch.cat(point_type, dim=0)
            ),
        },
        ("map_point", "to", "map_polygon"): {
            "edge_index": point_to_polygon_edge_index
        },
    }
    return map_data


def process_dynamic_map(dynamic_map_infos):
    """Gather every signal reading into one table, on four coarse states."""
    lane_ids = dynamic_map_infos["lane_id"]
    readings = []
    for step in range(len(lane_ids)):
        lane_id = lane_ids[step]
        readings.append(
            np.concatenate(
                [lane_id, np.ones_like(lane_id) * step, dynamic_map_infos["state"][step]],
                axis=0,
            )
        )
    table = pd.DataFrame(
        data=np.concatenate(readings, axis=1).transpose(1, 0),
        columns=["lane_id", "time_step", "state"],
    )
    table["time_step"] = table["time_step"].astype("int")
    table["lane_id"] = table["lane_id"].astype("int")
    table["state"] = table["state"].astype("str")
    for group in _SIGNAL_STATE_GROUPS:
        table.loc[table["state"].str.contains(group), ["state"]] = f"LANE_STATE_{group}"
    return table


def decode_tracks_from_proto(scenario):
    """Read every agent track, and mark which roles each track plays."""
    predicted = {entry.track_index for entry in scenario.tracks_to_predict}
    of_interest = set(scenario.objects_of_interest)

    object_id, object_type, states, valid, role = [], [], [], [], []
    for index, track in enumerate(scenario.tracks):
        object_id.append(track.id)
        object_type.append(track.object_type - 1)
        states.append(
            np.array(
                [
                    [
                        state.center_x,
                        state.center_y,
                        state.center_z,
                        state.length,
                        state.width,
                        state.height,
                        # Normalised to [-pi, pi); velocity is metres per second.
                        state.heading,
                        state.velocity_x,
                        state.velocity_y,
                    ]
                    for state in track.states
                ],
                dtype=np.float32,
            )
        )
        valid.append(np.array([state.valid for state in track.states]))

        plays = [False, False, False]
        plays[_ROLE_PREDICT] = index in predicted
        plays[_ROLE_INTEREST] = track.id in of_interest
        plays[_ROLE_EGO] = index == scenario.sdc_track_index
        role.append(plays)

    return {
        "object_id": np.array(object_id, dtype=np.int64),
        "object_type": np.array(object_type, dtype=np.uint8),
        "states": np.array(states, dtype=np.float32),
        "valid": np.array(valid, dtype=bool),
        "role": np.array(role, dtype=bool),
    }


def _line_point_type(family: str, feature) -> int:
    """The point code one line feature contributes."""
    if family == "lane":
        return _LANE_POINT_TYPE[feature.type]
    if family == "road_edge":
        return feature.type + _ROAD_EDGE_CODE_OFFSET
    return _ROAD_LINE_POINT_TYPE.get(feature.type, _ROAD_LINE_FALLBACK)


def _stamped_points(points: Iterable, code: int, ident: int) -> np.ndarray:
    """Points carried as rows of x, y, z, point code, owning feature id."""
    return np.stack(
        [np.array([x, y, z, code, ident]) for x, y, z in points], axis=0
    )


def _apply_stop_signs(map_features, lanes: List[Dict[str, Any]]) -> None:
    """Promote the lanes a stop sign governs, leaving bike lanes alone."""
    governed = {
        lane_id
        for feature in map_features
        if feature.WhichOneof("feature_data") == "stop_sign"
        for lane_id in feature.stop_sign.lane
    }
    for lane in lanes:
        # Some governed lanes are one point long and never became a feature.
        if lane["id"] in governed and lane["type"] < _STOP_SIGN_LANE_TYPE:
            lane["type"] = _STOP_SIGN_LANE_TYPE


def decode_map_features_from_proto(map_features):
    """Read the road, one flat point array plus an index per feature family."""
    map_infos: Dict[str, Any] = {family: [] for family in _polygon_types}
    polylines: List[np.ndarray] = []
    written = 0

    for feature in map_features:
        family = feature.WhichOneof("feature_data")
        if family is None:
            continue
        body = getattr(feature, family)

        if family in ("lane", "road_edge", "road_line"):
            if len(body.polyline) <= 1:
                continue
            code = _line_point_type(family, body)
            points = ((p.x, p.y, p.z) for p in body.polyline)
        elif family in _surface_point_type:
            code = _surface_point_type[family]
            corners = np.array([(p.x, p.y, p.z) for p in body.polygon], dtype=float)
            chosen = np.linspace(0, corners.shape[0], 4, endpoint=False, dtype=int)
            points = ((p[0], p[1], p[2]) for p in get_polylines_from_polygon(corners[chosen]))
        else:
            continue

        stamped = _stamped_points(points, code, feature.id)
        map_infos[family].append({
            "id": feature.id,
            "type": code,
            "polyline_index": (written, written + len(stamped)),
        })
        polylines.append(stamped)
        written += len(stamped)

    _apply_stop_signs(map_features, map_infos["lane"])

    if polylines:
        map_infos["all_polylines"] = np.concatenate(polylines, axis=0).astype(np.float32)
    else:
        print("Empty polylines.")
        map_infos["all_polylines"] = np.zeros((0, 8), dtype=np.float32)
    return map_infos


def decode_dynamic_map_states_from_proto(dynamic_map_states):
    """Read which signal showed which state at every step."""
    dynamic_map_infos: Dict[str, List[np.ndarray]] = {"lane_id": [], "state": []}
    for step in dynamic_map_states:
        dynamic_map_infos["lane_id"].append(
            np.array([[signal.lane for signal in step.lane_states]])
        )
        dynamic_map_infos["state"].append(
            np.array([[_SIGNAL_STATE_NAMES[signal.state] for signal in step.lane_states]])
        )
    return dynamic_map_infos


def _already_written(cache_path: Path, tfrecord_path: Optional[Path]) -> bool:
    """Whether this scenario was produced by an earlier run of this command."""
    if not cache_path.is_file():
        return False
    return tfrecord_path is None or tfrecord_path.is_file()


def wm2argo(file_path, split, output_dir, output_dir_tfrecords_splitted):
    """Turn one recording file into one cache sample per scenario it holds."""
    recordings = tf.data.TFRecordDataset(
        file_path, compression_type="", num_parallel_reads=3
    )
    for raw in recordings:
        raw = raw.numpy()
        scenario = scenario_pb2.Scenario()
        scenario.ParseFromString(bytes(raw))

        scenario_id = scenario.scenario_id
        cache_path = output_dir / f"{scenario_id}.pkl"
        tfrecord_path = (
            None
            if output_dir_tfrecords_splitted is None
            else output_dir_tfrecords_splitted / f"{scenario_id}.tfrecords"
        )
        if _already_written(cache_path, tfrecord_path):
            ensure_continuous_agent_cache_fields(cache_path)
            continue

        observed_step = scenario.current_time_index
        validate_observed_current_raw_step(observed_step, scenario_id=scenario_id)

        signals = process_dynamic_map(
            decode_dynamic_map_states_from_proto(scenario.dynamic_map_states)
        )
        map_data = get_map_features(
            decode_map_features_from_proto(scenario.map_features),
            signals.loc[signals["time_step"] == observed_step],
        )

        data = preprocess_map(map_data)
        agent_data = get_agent_features(
            decode_tracks_from_proto(scenario),
            split,
            num_steps=_STEPS_PER_SCENARIO,
            num_historical_steps=observed_step + 1,
        )
        agent_data.update(build_continuous_agent_cache_fields(agent_data))
        data["agent"] = agent_data
        data["scenario_id"] = scenario_id

        with open(cache_path, "wb+") as handle:
            pickle.dump(data, handle)
        if tfrecord_path is not None:
            with tf.io.TFRecordWriter(tfrecord_path.as_posix()) as writer:
                writer.write(raw)


def _recording_files(input_dir, split, max_files) -> List[str]:
    """The recordings this run covers, in a fixed order so runs are repeatable."""
    source = Path(input_dir) / split
    found = sorted(entry.as_posix() for entry in source.glob("*") if entry.is_file())
    if max_files is not None:
        if max_files <= 0:
            raise ValueError(f"max_files must be positive, got {max_files}.")
        found = found[:max_files]
    if not found:
        raise FileNotFoundError(f"No WOMD scenario files found under {source}.")
    return found


def batch_process9s_transformer(
    input_dir, output_dir, split, num_workers, max_files: int | None = None
):
    """Run the conversion over one split, one worker process per recording."""
    root = Path(output_dir)
    splitted = None
    if split == "validation":
        splitted = root / "validation_tfrecords_splitted"
        splitted.mkdir(exist_ok=True, parents=True)
    destination = root / split
    destination.mkdir(exist_ok=True, parents=True)

    recordings = _recording_files(input_dir, split, max_files)
    convert = partial(
        wm2argo,
        split=split,
        output_dir=destination,
        output_dir_tfrecords_splitted=splitted,
    )
    with multiprocessing.Pool(num_workers) as pool:
        progress = tqdm(pool.imap_unordered(convert, recordings),
                        total=len(recordings))
        for _ in progress:
            pass


def main() -> None:
    """Read the command line and run the conversion it asks for."""
    parser = ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Root containing training, validation, and testing WOMD scenario files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Destination root for the processed SMART cache.",
    )
    parser.add_argument(
        "--split",
        choices=("training", "validation", "testing"),
        default="validation",
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Optional deterministic prefix limit for smoke tests.",
    )
    chosen = parser.parse_args()
    batch_process9s_transformer(
        chosen.input_dir,
        chosen.output_dir,
        chosen.split,
        num_workers=chosen.num_workers,
        max_files=chosen.max_files,
    )


if __name__ == "__main__":
    main()
