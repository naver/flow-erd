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

"""Waymo scenario feature extraction and headless BEV rendering."""

from __future__ import annotations

import shutil
import subprocess
from copy import deepcopy
from typing import Any

import cv2
import numpy as np
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2

_COLORS = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
    "yellow": (255, 255, 0),
    "violet": (170, 0, 255),
    "butter": (252, 233, 79),
    "orange": (209, 92, 0),
    "chocolate": (143, 89, 2),
    "chameleon": (78, 154, 6),
    "sky_blue_0": (114, 159, 207),
    "sky_blue_1": (32, 74, 135),
    "plum": (92, 53, 102),
    "scarlet_red": (164, 0, 0),
    "aluminium_0": (238, 238, 236),
    "aluminium_1": (211, 215, 207),
    "aluminium_2": (66, 62, 64),
}

COLOR_BLACK = _COLORS["black"]
COLOR_WHITE = _COLORS["white"]
COLOR_RED = _COLORS["red"]
COLOR_GREEN = _COLORS["green"]
COLOR_CYAN = _COLORS["cyan"]
COLOR_MAGENTA = _COLORS["magenta"]
COLOR_YELLOW = _COLORS["yellow"]
COLOR_VIOLET = _COLORS["violet"]
COLOR_BUTTER = _COLORS["butter"]
COLOR_ORANGE = _COLORS["orange"]
COLOR_CHOCOLATE = _COLORS["chocolate"]
COLOR_CHAMELEON = _COLORS["chameleon"]
COLOR_SKY_BLUE_0 = _COLORS["sky_blue_0"]
COLOR_SKY_BLUE_1 = _COLORS["sky_blue_1"]
COLOR_PLUM = _COLORS["plum"]
COLOR_SCARLET_RED = _COLORS["scarlet_red"]
COLOR_ALUMINIUM_0 = _COLORS["aluminium_0"]
COLOR_ALUMINIUM_1 = _COLORS["aluminium_1"]
COLOR_ALUMINIUM_2 = _COLORS["aluminium_2"]

_DEFAULT_LANE_STYLE_SPEC = (
    ("white", 6),
    ("aluminium_2", 6),
    ("orange", 6),
    ("chocolate", 6),
    ("sky_blue_1", 4),
    ("plum", 4),
    ("butter", 2),
    ("magenta", 2),
    ("scarlet_red", 2),
    ("sky_blue_0", 4),
    ("chameleon", 4),
    ("violet", 4),
    ("butter", 2),
    ("scarlet_red", 2),
)
_DEFAULT_LANE_STYLE = tuple(
    (_COLORS[color_name], width) for color_name, width in _DEFAULT_LANE_STYLE_SPEC
)
_DEFAULT_SIGNAL_STYLE = (
    COLOR_ALUMINIUM_1,
    COLOR_RED,
    COLOR_YELLOW,
    COLOR_GREEN,
    COLOR_VIOLET,
)
_DEFAULT_ROLE_STYLE = (COLOR_CYAN, COLOR_CHAMELEON, COLOR_MAGENTA)
_COMMAND_LABELS = (
    "STATIONARY",
    "STRAIGHT",
    "STRAIGHT_LEFT",
    "STRAIGHT_RIGHT",
    "LEFT_U_TURN",
    "LEFT_TURN",
    "RIGHT_U_TURN",
    "RIGHT_TURN",
)
_SIGNAL_STATE_GROUPS = {
    0: 0,
    1: 1,
    4: 1,
    2: 2,
    5: 2,
    3: 3,
    6: 3,
    7: 4,
    8: 4,
}
_LANE_VISUAL_TYPES = {0: 1, 1: 0, 2: 1, 3: 3}
_POLYGON_VISUAL_TYPES = {"crosswalk": 9, "speed_bump": 10, "driveway": 11}


def _read_single_record_tfrecord(record_path: str) -> bytes:
    records = tf.data.TFRecordDataset(record_path, compression_type="")
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    for record in records.with_options(options).take(1):
        return bytes(record.numpy())
    raise RuntimeError(f"TFRecord file is empty: {record_path}")


def _sample_polygon_edge(start: np.ndarray, end: np.ndarray) -> list[list[Any]]:
    length = np.linalg.norm(start - end)
    direction = (end - start) / length
    samples: list[list[Any]] = []
    for offset in range(int(length) + 1):
        x, y, z = start + direction * offset
        samples.append([x, y, z])
    samples.append(list(end))
    return samples


def _planar_distance(first: np.ndarray, second: np.ndarray):
    return np.linalg.norm(np.subtract(first[:2], second[:2]))


def _get_polylines_from_polygon(polygon: np.ndarray) -> list[list[list[Any]]]:
    first_edge = _planar_distance(polygon[1], polygon[0])
    second_edge = _planar_distance(polygon[2], polygon[1])
    if first_edge > second_edge:
        first = _sample_polygon_edge(polygon[0], polygon[1])
        second = _sample_polygon_edge(polygon[2], polygon[3])
    else:
        first = _sample_polygon_edge(polygon[0], polygon[3])
        second = _sample_polygon_edge(polygon[2], polygon[1])
    return [first, first[::-1], second, second[::-1]]


def get_agent_features(
    scenario: scenario_pb2.Scenario,
    step_current: int,
):
    """Extract current-visible agent state arrays from a Waymo scenario."""

    predicted_track_groups = (
        [item.track_index for item in scenario.tracks_to_predict],
    )
    interest_id_groups = ([item for item in scenario.objects_of_interest],)
    valid_rows: list[list[bool]] = []
    xy_rows: list[list[list[float]]] = []
    yaw_rows: list[list[list[float]]] = []
    size_rows: list[list[float]] = []
    role_rows: list[list[bool]] = []
    object_ids: list[int] = []

    for track_index, track in enumerate(scenario.tracks):
        if not track.states[step_current].valid:
            continue
        object_ids.append(track.id)
        valid_rows.append([state.valid for state in track.states])
        xy_rows.append([[state.center_x, state.center_y] for state in track.states])
        yaw_rows.append([[state.heading] for state in track.states])
        current = track.states[step_current]
        size_rows.append([current.length, current.width, current.height])
        role = [False, False, False]
        if track_index in predicted_track_groups:
            role[2] = True
        if track.id in interest_id_groups:
            role[1] = True
        if track_index == scenario.sdc_track_index:
            role[0] = True
        role_rows.append(role)

    return (
        np.array(valid_rows),
        np.array(xy_rows),
        np.array(yaw_rows),
        np.array(size_rows),
        np.array(role_rows),
        np.array(object_ids),
    )


def get_traffic_light_features(
    tl_features,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Collapse Waymo arrow/non-arrow signals into five visual states."""

    states_by_step: list[np.ndarray] = []
    lanes_by_step: list[np.ndarray] = []
    for dynamic_state in tl_features:
        visual_states: list[int] = []
        lane_ids: list[int] = []
        for lane_state in dynamic_state.lane_states:
            visual_states.append(_SIGNAL_STATE_GROUPS[lane_state.state])
            lane_ids.append(lane_state.lane)
        states_by_step.append(np.array(visual_states))
        lanes_by_step.append(np.array(lane_ids))
    return states_by_step, lanes_by_step


def _append_polyline_feature(
    points: Any,
    feature_id: int,
    visual_type: int,
    xyz: list[Any],
    ids: list[int],
    types: list[int],
) -> None:
    xyz.append([[point.x, point.y, point.z] for point in points][::2])
    ids.append(feature_id)
    types.append(visual_type)


def _stroke_polyline(
    image: np.ndarray,
    pixel_path: np.ndarray,
    color,
    width: int,
) -> None:
    cv2.polylines(image, [pixel_path], False, color, width, cv2.LINE_AA)


def get_map_features(
    map_features,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Convert Waymo vector-map protobufs into renderer polylines."""

    xyz: list[Any] = []
    ids: list[int] = []
    types: list[int] = []
    for map_feature in map_features:
        kind = map_feature.WhichOneof("feature_data")
        if kind is None:
            continue
        feature = getattr(map_feature, kind)
        if kind == "lane":
            _append_polyline_feature(
                feature.polyline,
                map_feature.id,
                _LANE_VISUAL_TYPES[feature.type],
                xyz,
                ids,
                types,
            )
            continue
        if kind == "stop_sign":
            for lane_id in feature.lane:
                lane_index = ids.index(lane_id)
                if types[lane_index] < 2:
                    types[lane_index] = 2
            continue
        if kind == "road_edge":
            assert feature.type > 0
            _append_polyline_feature(
                feature.polyline,
                map_feature.id,
                feature.type + 3,
                xyz,
                ids,
                types,
            )
            continue
        if kind == "road_line":
            assert feature.type > 0
            if feature.type == 1:
                visual_type = 6
            elif feature.type == 2:
                visual_type = 7
            elif feature.type == 3:
                visual_type = 8
            elif feature.type in (4, 5):
                visual_type = 12
            else:
                visual_type = 13
            _append_polyline_feature(
                feature.polyline,
                map_feature.id,
                visual_type,
                xyz,
                ids,
                types,
            )
            continue
        if kind in _POLYGON_VISUAL_TYPES:
            polygon = np.array(
                [[point.x, point.y, point.z] for point in feature.polygon]
            )
            corners = np.linspace(
                0,
                polygon.shape[0],
                4,
                endpoint=False,
                dtype=int,
            )
            paths = _get_polylines_from_polygon(polygon[corners])
            xyz.extend(paths)
            ids.extend([map_feature.id] * len(paths))
            types.extend([_POLYGON_VISUAL_TYPES[kind]] * len(paths))
            continue
        raise ValueError

    return (
        [np.stack(polyline) for polyline in xyz],
        np.array(ids),
        np.array(types),
    )


class VisWaymo:
    """Rasterize map, signal, ground-truth, and predicted agent layers."""

    def __init__(
        self,
        scenario_path,
        save_dir,
        px_per_m=10.0,
        video_size=960,
        n_step=91,
        step_current=10,
        vis_ghost_gt=True,
        agent_role_style=None,
        lane_style=None,
        tl_style=None,
        canvas_color=None,
        road_fill=None,
        store_map_frames=False,
        tl_realistic=False,
        tl_freeze_last=False,
    ):
        vars(self).update(
            px_per_m=px_per_m,
            video_size=video_size,
            n_step=n_step,
            step_current=step_current,
            vis_ghost_gt=vis_ghost_gt,
            tl_realistic=tl_realistic,
            tl_freeze_last=tl_freeze_last,
        )
        self.px_agent2bottom = video_size // 2
        self.lane_style = lane_style or list(_DEFAULT_LANE_STYLE)
        self.tl_style = tl_style or list(_DEFAULT_SIGNAL_STYLE)
        self.agent_role_style = agent_role_style or list(_DEFAULT_ROLE_STYLE)
        self.agent_cmd_txt = list(_COMMAND_LABELS)

        scenario = scenario_pb2.Scenario()
        scenario.ParseFromString(_read_single_record_tfrecord(scenario_path))
        self.save_dir = save_dir
        save_dir.mkdir(exist_ok=True, parents=True)

        map_xyz, map_ids, map_types = get_map_features(scenario.map_features)
        signal_states, signal_lanes = get_traffic_light_features(
            scenario.dynamic_map_states
        )
        valid, xy, yaw, size, role, _ = get_agent_features(
            scenario,
            step_current=step_current,
        )
        base_map, self.top_left_px = self._register_map(map_xyz, px_per_m)
        if canvas_color is not None:
            base_map[:] = canvas_color
        if road_fill is not None:
            fill_color, half_widths = road_fill
            for polyline_index, visual_type in enumerate(map_types):
                half_width = half_widths.get(int(visual_type))
                if half_width is None:
                    continue
                cv2.polylines(
                    base_map,
                    [self._to_pixel(map_xyz[polyline_index][:, :2])],
                    isClosed=False,
                    color=fill_color,
                    thickness=max(
                        2,
                        int(round(2.0 * half_width * self.px_per_m)),
                    ),
                    lineType=cv2.LINE_AA,
                )
        self._draw_map(base_map, map_xyz, map_types)

        map_frames = [base_map.copy() for _ in range(n_step)]
        self._draw_traffic_lights(
            map_frames,
            signal_states,
            signal_lanes,
            map_xyz,
            map_ids,
        )
        self.im_map_frames = map_frames if store_map_frames else None

        ground_truth = deepcopy(map_frames)
        self._draw_agents(ground_truth, valid, xy, yaw, size, role)
        self.im_gt_blended: list[np.ndarray] = []
        if vis_ghost_gt:
            agent_layers = [np.zeros_like(base_map) for _ in range(n_step)]
            self._draw_agents(agent_layers, valid, xy, yaw, size, role)
            self.im_gt_blended.extend(
                cv2.addWeighted(agent_layer, 0.6, map_frame, 1, 0)
                for agent_layer, map_frame in zip(
                    agent_layers,
                    map_frames,
                )
            )
        else:
            for step_index, map_frame in enumerate(map_frames):
                source = ground_truth[step_index] if step_index <= 10 else map_frame
                self.im_gt_blended.append(deepcopy(source))

    @staticmethod
    def _register_map(
        mp_xyz: list[np.ndarray],
        px_per_m: float,
        edge_px: int = 100,
    ) -> tuple[np.ndarray, np.ndarray]:
        x_min = min(polyline[:, 0].min() for polyline in mp_xyz)
        x_max = max(polyline[:, 0].max() for polyline in mp_xyz)
        y_min = min(polyline[:, 1].min() for polyline in mp_xyz)
        y_max = max(polyline[:, 1].max() for polyline in mp_xyz)
        scaled = (np.array([x_min, x_max, y_min, y_max]) * px_per_m).astype(np.int64)
        left = int(scaled[0]) - edge_px
        right = int(scaled[1]) + edge_px
        top = -int(scaled[3]) - edge_px
        bottom = -int(scaled[2]) + edge_px
        canvas = np.zeros((bottom - top, right - left, 3), dtype=np.uint8)
        return canvas, np.array([left, top], dtype=np.float32)

    def _draw_map(
        self,
        raster_map: np.ndarray,
        mp_xyz: list[np.ndarray],
        mp_type: np.ndarray,
    ) -> None:
        for polyline, visual_type in zip(mp_xyz, mp_type):
            color, thickness = self.lane_style[visual_type]
            _stroke_polyline(
                raster_map,
                self._to_pixel(polyline[:, :2]),
                color,
                thickness,
            )

    def _draw_traffic_lights(
        self,
        input_images: list[np.ndarray],
        tl_lane_state: list[np.ndarray],
        tl_lane_id: list[np.ndarray],
        mp_xyz: list[np.ndarray],
        mp_id: np.ndarray,
    ) -> None:
        last_recorded = next(
            (
                index
                for index in range(len(tl_lane_state) - 1, -1, -1)
                if len(tl_lane_state[index]) > 0
            ),
            None,
        )
        for step_index, image in enumerate(input_images):
            source_index = step_index
            missing = step_index >= len(tl_lane_state)
            empty = not missing and len(tl_lane_state[step_index]) == 0
            if missing or (self.tl_freeze_last and empty):
                if not self.tl_freeze_last or last_recorded is None:
                    continue
                source_index = last_recorded
            for state, lane_id in zip(
                tl_lane_state[source_index],
                tl_lane_id[source_index],
            ):
                lane_index = np.argwhere(mp_id == lane_id).item()
                pixels = self._to_pixel(mp_xyz[lane_index][:, :2])
                if self.tl_realistic:
                    self._draw_realistic_traffic_light(image, pixels, state)
                else:
                    _stroke_polyline(image, pixels, self.tl_style[state], 8)
                    if 1 <= state <= 3:
                        cv2.drawMarker(
                            image,
                            pixels[-1],
                            color=self.tl_style[state],
                            markerType=cv2.MARKER_TILTED_CROSS,
                            markerSize=10,
                            thickness=6,
                        )

    def _draw_realistic_traffic_light(
        self,
        step_image: np.ndarray,
        pos: np.ndarray,
        state: int,
    ) -> None:
        state_color = self.tl_style[state]
        _stroke_polyline(step_image, pos, state_color, 2)
        if pos.shape[0] >= 2:
            direction = (pos[-1] - pos[-2]).astype(np.float64)
            length = float(np.linalg.norm(direction))
            if length > 1e-6:
                perpendicular = np.array([-direction[1], direction[0]]) / length
                offset = perpendicular * 1.7 * self.px_per_m
                first = np.round(pos[-1] + offset).astype(np.int32)
                second = np.round(pos[-1] - offset).astype(np.int32)
                cv2.line(
                    step_image,
                    tuple(first),
                    tuple(second),
                    color=(226, 229, 232),
                    thickness=3,
                    lineType=cv2.LINE_AA,
                )
        cv2.circle(step_image, tuple(pos[-1]), 9, (44, 46, 49), -1, cv2.LINE_AA)
        cv2.circle(step_image, tuple(pos[-1]), 6, state_color, -1, cv2.LINE_AA)

    def _draw_agents(
        self,
        input_images,
        ag_valid,
        ag_xy,
        ag_yaw,
        ag_size,
        ag_role,
    ):
        for step_index, image in enumerate(input_images):
            if step_index >= ag_valid.shape[1]:
                continue
            valid = ag_valid[:, step_index]
            positions = ag_xy[:, step_index]
            yaw_column = ag_yaw[:, step_index]
            boxes = self._to_pixel(
                self._get_agent_bbox(valid, positions, yaw_column, ag_size)
            )
            heading_start = self._to_pixel(positions[valid])
            yaw = yaw_column[:, 0][valid]
            heading_end = self._to_pixel(
                positions[valid] + 1.5 * np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
            )
            roles = ag_role[valid]
            for agent_index, role in enumerate(roles):
                if role.any():
                    color = self.agent_role_style[np.where(role)[0].min()]
                else:
                    color = COLOR_ALUMINIUM_0
                cv2.fillConvexPoly(image, boxes[agent_index], color=color)
                cv2.arrowedLine(
                    image,
                    heading_start[agent_index],
                    heading_end[agent_index],
                    COLOR_BLACK,
                    4,
                    cv2.LINE_AA,
                    0,
                    0.6,
                )

    def _to_pixel(self, pos: np.ndarray) -> np.ndarray:
        pixels = pos * self.px_per_m
        pixels[..., 0] = pixels[..., 0] - self.top_left_px[0]
        pixels[..., 1] = -pixels[..., 1] - self.top_left_px[1]
        return np.rint(pixels).astype("int32")

    @staticmethod
    def _get_agent_bbox(
        agent_valid,
        agent_pos,
        agent_yaw,
        agent_size,
    ):
        yaw = agent_yaw[agent_valid]
        forward = np.concatenate((np.cos(yaw), np.sin(yaw)), axis=-1)
        right = np.concatenate((np.sin(yaw), -np.cos(yaw)), axis=-1)
        half_length = 0.5 * agent_size[agent_valid, 0:1] * forward
        half_width = 0.5 * agent_size[agent_valid, 1:2] * right
        offsets = np.stack(
            (
                -half_length + half_width,
                half_length + half_width,
                half_length - half_width,
                -half_length - half_width,
            ),
            axis=1,
        )
        centers = agent_pos[agent_valid]
        return centers[:, None, :].repeat(4, 1) + offsets


def open_ffmpeg_mp4_writer(
    out_path: str,
    width: int,
    height: int,
    fps: float,
    pix_fmt: str = "rgb24",
):
    """Open an H.264 process that accepts raw frames through stdin."""

    executable = shutil.which("ffmpeg")
    if executable is None:
        return None
    command = [
        executable,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        out_path,
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def save_images_to_mp4(
    images: list[np.ndarray],
    out_path: str,
    fps=20,
) -> None:
    """Encode same-shaped RGB uint8 frames, padding odd dimensions if needed."""

    if not images:
        raise ValueError("save_images_to_mp4 received an empty image list.")
    shape = images[0].shape
    if len(shape) != 3 or shape[2] != 3:
        raise RuntimeError(f"Expected RGB frames with shape [H, W, 3], got {shape}.")

    height, width = shape[:2]
    bottom_padding = height % 2
    right_padding = width % 2
    output_size = (width + right_padding, height + bottom_padding)

    def padded(frame: np.ndarray) -> np.ndarray:
        if frame.shape != shape:
            raise RuntimeError(
                f"Inconsistent frame shape {frame.shape}; expected {shape}."
            )
        if frame.dtype != np.uint8:
            raise RuntimeError(
                f"Expected uint8 frames for video export, got {frame.dtype}."
            )
        if bottom_padding or right_padding:
            return cv2.copyMakeBorder(
                frame,
                0,
                bottom_padding,
                0,
                right_padding,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        return frame

    encoder = open_ffmpeg_mp4_writer(
        out_path,
        output_size[0],
        output_size[1],
        fps,
    )
    if encoder is not None:
        try:
            for frame in images:
                encoder.stdin.write(np.ascontiguousarray(padded(frame)).tobytes())
        finally:
            encoder.stdin.close()
            encoder.wait()
        if encoder.returncode == 0:
            return

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        output_size,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {out_path}.")
    try:
        for frame in images:
            writer.write(cv2.cvtColor(padded(frame), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
