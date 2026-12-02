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
#
# The algorithm implemented here also derives from SMART
# (https://github.com/rainmaker22/SMART/tree/0a312f3dca404b97d9e6a84a26839da9bed88956),
# Copyright SMART authors, Apache License 2.0 (licenses/SMART_LICENSE).

"""Turn Waymo road geometry into the fixed-size polyline tokens the model reads.

Three things happen here. A surface polygon (a crosswalk, a speed bump, a
driveway) is walked around its longer pair of edges so that it becomes a
polyline like every other road feature. A polyline is then resampled onto an
even spacing and cut into overlapping windows of a fixed span, because the map
encoder consumes windows rather than whole roads. Finally every window of every
polygon is stacked into the flat token arrays the cache stores.

The arithmetic is deliberately literal: the window count follows from integer
division on the resampled point count, and the resampling grid comes from
``numpy.arange``, so both are sensitive to the exact point count rather than to
a tolerance. Keep it that way; a change of one point changes array shapes
downstream, not just values.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import torch
from scipy.interpolate import interp1d

# One resampled point every half metre, windows spanning five metres, and the
# three points per window that the map encoder actually stores.
SAMPLE_SPACING_M = 0.5
WINDOW_SPAN_M = 5
POINTS_KEPT_PER_WINDOW = 3
# Neighbouring raw points further apart than this are a gap, not a road: the
# polyline is cut there and each side resampled on its own.
GAP_THRESHOLD_M = 3
# A leftover tail shorter than this carries too little shape to be worth a
# window of its own.
MIN_TAIL_POINTS = 3
# Far outside any real map, and still inside the range of float16.
EMPTY_MAP_SENTINEL = 6e4


def _walk_edge(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Points one metre apart from ``start`` towards ``end``, plus ``end``.

    The count is ``int(length) + 1``, so a 4.5 metre edge yields five evenly
    spaced points and then the true end point, six in total.
    """
    span = np.linalg.norm(start - end)
    step = (end - start) / span
    whole_metres = np.arange(int(span) + 1)
    walked = start + whole_metres[:, None] * step
    return np.concatenate([walked, end[None, :]], axis=0)


def get_polylines_from_polygon(polygon: np.ndarray) -> np.ndarray:
    """Walk a four-corner surface polygon out into a closed polyline.

    The two longer opposite edges are walked, and each is then traversed back
    the way it came so the result closes on itself.
    """
    def flat_length(here: int, there: int) -> float:
        return float(np.linalg.norm((polygon[here] - polygon[there])[:2]))

    first_edge, second_edge = flat_length(1, 0), flat_length(2, 1)
    if first_edge > second_edge:
        near, far = _walk_edge(polygon[0], polygon[1]), _walk_edge(polygon[2], polygon[3])
    else:
        near, far = _walk_edge(polygon[0], polygon[3]), _walk_edge(polygon[2], polygon[1])
    return np.concatenate([near, near[::-1], far, far[::-1]], axis=0)


def _gap_free_runs(polyline: np.ndarray) -> List[Dict[str, np.ndarray]]:
    """Split one polyline where consecutive points jump, keeping arc lengths."""
    steps = np.linalg.norm(polyline[1:, :2] - polyline[:-1, :2], axis=-1)
    steps = np.concatenate([[0], steps])
    cuts = np.concatenate([[0], np.where(steps > GAP_THRESHOLD_M)[0], [polyline.shape[0]]])
    runs = []
    for previous, following in zip(cuts[:-1], cuts[1:]):
        runs.append({
            "arc_length": np.cumsum(steps[previous:following]) - steps[previous],
            "points": polyline[previous:following],
        })
    return runs


def _resample(run: Dict[str, np.ndarray]) -> np.ndarray:
    """Place a point every ``SAMPLE_SPACING_M`` along the run, ending on its end."""
    arc_length = run["arc_length"]
    along = interp1d(arc_length, run["points"], axis=0)
    grid = np.arange(0, arc_length[-1], SAMPLE_SPACING_M)
    grid = np.concatenate([grid, arc_length[[-1]]])
    return along(grid)


def _with_heading(points: np.ndarray) -> torch.Tensor:
    """Append the direction each point is heading in, repeating the last one."""
    located = torch.from_numpy(points)
    heading = torch.atan2(
        located[1:, 1] - located[:-1, 1],
        located[1:, 0] - located[:-1, 0],
    )
    heading = torch.cat([heading, heading[-1:]], -1)[..., None]
    return torch.cat([located, heading], -1)


def _window_layout(count: int, window: int) -> Dict[str, int]:
    """How many whole windows fit, and how many points are left over."""
    if count >= window + 1:
        return {
            "leftover": (count - (window + 1)) % window,
            "tail_start": ((count - (window + 1)) // window + 1) * window,
        }
    return {"leftover": count, "tail_start": 0}


def _interplating_polyline(polylines, distance=SAMPLE_SPACING_M, split_distace=WINDOW_SPAN_M):
    """Resample one polygon's points and cut them into fixed-span windows."""
    window = int(split_distace / distance)
    windows: List[torch.Tensor] = []
    for run in _gap_free_runs(polylines):
        if len(run["arc_length"]) < 2:
            continue
        even = _resample(run)
        layout = _window_layout(even.shape[0], window)
        located = _with_heading(even)

        cut: Optional[torch.Tensor] = None
        if located.shape[0] >= window + 1:
            cut = located.unfold(dimension=0, size=window + 1, step=window)
            cut = cut.transpose(1, 2)[:, ::window // (POINTS_KEPT_PER_WINDOW - 1), :]
        if layout["leftover"] >= MIN_TAIL_POINTS:
            tail = located[layout["tail_start"]:]
            tail = tail[torch.linspace(
                0, tail.shape[0] - 1, steps=POINTS_KEPT_PER_WINDOW).long()]
            cut = tail.unsqueeze(0) if cut is None else torch.cat(
                [cut, tail.unsqueeze(0)], dim=0)
        if cut is not None:
            windows.append(cut)
    if not windows:
        return None
    return torch.cat(windows, dim=0).to(torch.float32)


def _empty_map() -> Dict[str, Any]:
    """What the cache stores for a scenario whose map yielded no window."""
    return {
        "map_save": {
            "traj_pos": torch.zeros([1, POINTS_KEPT_PER_WINDOW, 2],
                                    dtype=torch.float32) + EMPTY_MAP_SENTINEL,
            "traj_theta": torch.zeros([1], dtype=torch.float32),
        },
        "pt_token": {
            **{
                field: torch.tensor([0], dtype=torch.uint8)
                for field in ("type", "pl_type", "light_type")
            },
            "num_nodes": 1,
        },
    }


def preprocess_map(map_data):
    """Cut every polygon into windows and stack them into flat token arrays."""
    membership = map_data["map_point", "to", "map_polygon"]["edge_index"]
    gathered: Dict[str, List[torch.Tensor]] = {
        field: []
        for field in ("position", "heading", "point", "polygon", "light")
    }
    positions = gathered["position"]
    headings = gathered["heading"]
    point_kinds = gathered["point"]
    polygon_kinds = gathered["polygon"]
    light_kinds = gathered["light"]

    for polygon in sorted(torch.unique(membership[1])):
        owned = membership[0, membership[1] == polygon]
        if len(owned) <= 2:
            continue

        windows = _interplating_polyline(
            map_data["map_point"]["position"][owned, :2].numpy()
        )
        if windows is None:
            continue

        count = windows.shape[0]
        positions.append(windows[..., :2])
        headings.append(windows[..., 2])
        point_kinds.append(map_data["map_point"]["type"][owned][0].repeat(count))
        polygon_kinds.append(map_data["map_polygon"]["type"][polygon].repeat(count))
        light_kinds.append(map_data["map_polygon"]["light_type"][polygon].repeat(count))

    if not positions:
        return _empty_map()

    traj_pos = torch.cat(positions, dim=0)
    return {
        "map_save": {
            "traj_pos": traj_pos,
            "traj_theta": torch.cat(headings, dim=0)[:, 0],
        },
        "pt_token": {
            "type": torch.cat(point_kinds, dim=0),
            "pl_type": torch.cat(polygon_kinds, dim=0),
            "light_type": torch.cat(light_kinds, dim=0),
            "num_nodes": traj_pos.shape[0],
        },
    }
