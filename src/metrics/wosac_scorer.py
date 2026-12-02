# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
#
# Metric definition attribution: this file is an independent PyTorch
# implementation of the Waymo Open Dataset Sim Agents Challenge metric. The
# metric definition, its configuration files and the published reference values
# come from Waymo:
#   https://github.com/waymo-research/waymo-open-dataset/tree/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/wdl_limited/sim_agents_metrics
# No Waymo source line is copied here. The Waymo configuration files read by
# this module keep Waymo's BSD-3-Clause notice (licenses/WAYMO_WOSAC_LICENSE).
"""GPU-native implementation of the public WOSAC 2025 metric."""

from __future__ import annotations

import math
import os
from typing import Iterable

import torch
from torch import Tensor
from waymo_open_dataset.protos import sim_agents_metrics_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs


_DT = 0.1
_FUTURE_STEPS = 80
_VEHICLE_TYPE = 1
_SURFACE_STREET = 2
_STOP_SIGNAL_STATES = (1, 4)
_LARGE_DISTANCE = 1.0e10
_CORNER_ROUNDING_FACTOR = 0.7
_MAX_TTC = 5.0
_ROAD_Z_STRETCH = 3.0
_ROAD_QUERY_CHUNK = max(128, int(os.environ.get("FLOW_ERD_WOSAC_MAP_CHUNK", "2048")))
_PAIR_CHUNK = max(32768, int(os.environ.get("FLOW_ERD_WOSAC_PAIR_CHUNK", "262144")))


def _tensor(values, *, device, dtype=torch.float32) -> Tensor:
    return torch.as_tensor(values, device=device, dtype=dtype)


def _extract_tracks(scenario, object_ids: list[int], *, device) -> tuple[Tensor, ...]:
    tracks_by_id = {int(track.id): track for track in scenario.tracks}
    states, valid, object_types = [], [], []
    for object_id in object_ids:
        track = tracks_by_id[object_id]
        object_types.append(int(track.object_type))
        states.append(
            [
                (
                    float(state.center_x),
                    float(state.center_y),
                    float(state.center_z),
                    float(state.length),
                    float(state.width),
                    float(state.height),
                    float(state.heading),
                )
                for state in track.states
            ]
        )
        valid.append([bool(state.valid) for state in track.states])
    return (
        _tensor(object_ids, device=device, dtype=torch.int64),
        _tensor(states, device=device),
        _tensor(valid, device=device, dtype=torch.bool),
        _tensor(object_types, device=device, dtype=torch.int64),
    )


def _cross_2d(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _extract_road_segments(scenario, *, device) -> dict[str, Tensor]:
    polylines = []
    for feature in scenario.map_features:
        if feature.WhichOneof("feature_data") != "road_edge":
            continue
        points = [
            (float(point.x), float(point.y), float(point.z))
            for point in feature.road_edge.polyline
        ]
        if len(points) >= 2:
            polylines.append(points)

    max_road_points = max((len(points) for points in polylines), default=0)
    starts, ends = [], []
    prior_starts, prior_ends = [], []
    next_starts, next_ends = [], []
    prior_valid, next_valid = [], []
    convex_before, convex_after = [], []
    for points in polylines:
        directions = [
            (
                points[index + 1][0] - points[index][0],
                points[index + 1][1] - points[index][1],
            )
            for index in range(len(points) - 1)
        ]
        cyclic = (
            sum((points[0][axis] - points[-1][axis]) ** 2 for axis in range(3)) < 1.0
        )
        wraps_padding_boundary = cyclic and len(points) == max_road_points
        last_segment = len(directions) - 1
        for index, direction in enumerate(directions):
            prior_index = (
                index - 1
                if index > 0
                else (last_segment if wraps_padding_boundary else 0)
            )
            next_index = (
                index + 1
                if index < last_segment
                else (0 if wraps_padding_boundary else last_segment)
            )
            prior_direction = directions[prior_index]
            next_direction = directions[next_index]
            starts.append(points[index])
            ends.append(points[index + 1])
            prior_starts.append(points[prior_index])
            prior_ends.append(points[prior_index + 1])
            next_starts.append(points[next_index])
            next_ends.append(points[next_index + 1])
            prior_valid.append(index > 0 or not cyclic or wraps_padding_boundary)
            next_valid.append(
                index < last_segment or not cyclic or wraps_padding_boundary
            )
            convex_before.append(
                prior_direction[0] * direction[1] - prior_direction[1] * direction[0]
                > 0.0
            )
            convex_after.append(
                direction[0] * next_direction[1] - direction[1] * next_direction[0]
                > 0.0
            )
    if not starts:
        empty = torch.empty((0, 3), dtype=torch.float32, device=device)
        empty_bool = torch.empty((0,), dtype=torch.bool, device=device)
        return {
            "road_start": empty,
            "road_end": empty.clone(),
            "road_prior_start": empty.clone(),
            "road_prior_end": empty.clone(),
            "road_next_start": empty.clone(),
            "road_next_end": empty.clone(),
            "road_prior_valid": empty_bool,
            "road_next_valid": empty_bool.clone(),
            "road_convex_before": empty_bool.clone(),
            "road_convex_after": empty_bool.clone(),
        }
    return {
        "road_start": _tensor(starts, device=device),
        "road_end": _tensor(ends, device=device),
        "road_prior_start": _tensor(prior_starts, device=device),
        "road_prior_end": _tensor(prior_ends, device=device),
        "road_next_start": _tensor(next_starts, device=device),
        "road_next_end": _tensor(next_ends, device=device),
        "road_prior_valid": _tensor(prior_valid, device=device, dtype=torch.bool),
        "road_next_valid": _tensor(next_valid, device=device, dtype=torch.bool),
        "road_convex_before": _tensor(convex_before, device=device, dtype=torch.bool),
        "road_convex_after": _tensor(convex_after, device=device, dtype=torch.bool),
    }


def _extract_lanes_and_signals(scenario, *, device) -> dict[str, Tensor]:
    lanes: list[tuple[int, list[tuple[float, float, float]]]] = []
    for feature in scenario.map_features:
        if feature.WhichOneof("feature_data") != "lane":
            continue
        if int(feature.lane.type) != _SURFACE_STREET:
            continue
        points = [
            (float(point.x), float(point.y), float(point.z))
            for point in feature.lane.polyline
        ]
        if len(points) >= 2:
            lanes.append((int(feature.id), points))

    max_lane_points = max((len(points) for _, points in lanes), default=0)
    lane_points: dict[int, tuple[Tensor, int]] = {}
    lane_starts, lane_ends, lane_segment_ids = [], [], []
    for lane_id, points in lanes:
        padded = points + [(0.0, 0.0, 0.0)] * (max_lane_points - len(points))
        # Match Waymo's public tensorization contract, including the final
        # valid-to-padding segment for shorter polylines.
        num_segments = len(points) if len(points) < max_lane_points else len(points) - 1
        lane_points[lane_id] = (_tensor(padded, device="cpu"), num_segments)
        for segment_index in range(num_segments):
            lane_starts.append(padded[segment_index])
            lane_ends.append(padded[segment_index + 1])
            lane_segment_ids.append(lane_id)

    if lane_starts:
        lane_start = _tensor(lane_starts, device=device)
        lane_end = _tensor(lane_ends, device=device)
        lane_segment_id = _tensor(lane_segment_ids, device=device, dtype=torch.int64)
    else:
        lane_start = torch.empty((0, 3), dtype=torch.float32, device=device)
        lane_end = lane_start.clone()
        lane_segment_id = torch.empty((0,), dtype=torch.int64, device=device)

    traffic_signals = [
        list(dynamic_state.lane_states) for dynamic_state in scenario.dynamic_map_states
    ]
    all_signal_lane_ids = list(
        set(
            int(state.lane)
            for states_at_time in traffic_signals
            for state in states_at_time
        )
    )
    if not all_signal_lane_ids:
        all_signal_lane_ids = [-1]
    num_steps = len(traffic_signals)
    num_signals = len(all_signal_lane_ids)
    signal_state = torch.zeros((num_steps, num_signals), dtype=torch.int64)
    signal_stop = torch.zeros((num_steps, num_signals, 2), dtype=torch.float32)
    signal_lookup = {
        lane_id: index for index, lane_id in enumerate(all_signal_lane_ids)
    }
    for step, states_at_time in enumerate(traffic_signals):
        for state in states_at_time:
            signal_index = signal_lookup[int(state.lane)]
            signal_state[step, signal_index] = int(state.state)
            signal_stop[step, signal_index] = torch.tensor(
                (float(state.stop_point.x), float(state.stop_point.y))
            )

    signal_lane = torch.tensor(all_signal_lane_ids, dtype=torch.int64).repeat(
        num_steps, 1
    )
    fence_start = torch.zeros((num_steps, num_signals, 2), dtype=torch.float32)
    fence_end = torch.zeros_like(fence_start)
    signal_lane_valid = torch.zeros((num_steps, num_signals), dtype=torch.bool)
    for signal_index, lane_id in enumerate(all_signal_lane_ids):
        lane = lane_points.get(lane_id)
        if lane is None:
            continue
        points, num_segments = lane
        start = points[:num_segments, :2]
        end = points[1 : num_segments + 1, :2]
        direction = end - start
        denominator = (direction * direction).sum(dim=-1)
        for step in range(num_steps):
            stop = signal_stop[step, signal_index]
            offset = stop - start
            rel = torch.where(
                denominator != 0.0,
                (offset * direction).sum(dim=-1) / denominator,
                torch.zeros_like(denominator),
            )
            distance = torch.linalg.vector_norm(
                offset + direction * rel.clamp(0.0, 1.0).unsqueeze(-1),
                dim=-1,
            )
            nearest = int(distance.argmin())
            fence_start[step, signal_index] = start[nearest]
            fence_end[step, signal_index] = end[nearest]
            signal_lane_valid[step, signal_index] = True

    return {
        "lane_start": lane_start,
        "lane_end": lane_end,
        "lane_segment_id": lane_segment_id,
        "signal_lane": signal_lane.to(device=device),
        "signal_state": signal_state.to(device=device),
        "signal_stop": signal_stop.to(device=device),
        "signal_fence_start": fence_start.to(device=device),
        "signal_fence_end": fence_end.to(device=device),
        "signal_lane_valid": signal_lane_valid.to(device=device),
    }


def extract_gt_scenario(scenario, device) -> dict:
    """Convert one Waymo Scenario into immutable tensors used by the scorer."""
    device = torch.device(device)
    challenge = submission_specs.ChallengeType.SIM_AGENTS
    sim_ids = [
        int(value) for value in submission_specs.get_sim_agent_ids(scenario, challenge)
    ]
    evaluated_ids = [
        int(value)
        for value in submission_specs.get_evaluation_sim_agent_ids(scenario, challenge)
    ]
    object_id, logged_states, logged_valid, object_type = _extract_tracks(
        scenario, sim_ids, device=device
    )
    return {
        "scenario_id": str(scenario.scenario_id),
        "object_id": object_id,
        "evaluated_object_id": _tensor(evaluated_ids, device=device, dtype=torch.int64),
        "logged_states": logged_states,
        "logged_valid": logged_valid,
        "object_type": object_type,
        "current_time_index": int(scenario.current_time_index),
        **_extract_road_segments(scenario, device=device),
        **_extract_lanes_and_signals(scenario, device=device),
    }


def _wrap_angle(value: Tensor) -> Tensor:
    return torch.remainder(value + math.pi, 2.0 * math.pi) - math.pi


def _wrap_angular_acceleration(value: Tensor) -> Tensor:
    # Equivalent angle formulas use this order to preserve GPU histogram bins.
    return torch.atan2(torch.sin(value), torch.cos(value))


def _central_diff(value: Tensor) -> Tensor:
    output = torch.full_like(value, torch.nan)
    output[..., 1:-1] = (value[..., 2:] - value[..., :-2]) / 2.0
    return output


def _central_logical_and(value: Tensor) -> Tensor:
    output = torch.zeros_like(value)
    output[..., 1:-1] = value[..., 2:] & value[..., :-2]
    return output


def _kinematic_features(states: Tensor) -> dict[str, Tensor]:
    position = states[..., :3]
    heading = states[..., 3]
    displacement = _central_diff(position.transpose(-1, -2)).transpose(-1, -2)
    squared_distance = (
        displacement[..., 0] * displacement[..., 0]
        + displacement[..., 1] * displacement[..., 1]
        + displacement[..., 2] * displacement[..., 2]
    )
    linear_speed = torch.sqrt(squared_distance) / _DT
    linear_acceleration = _central_diff(linear_speed) / _DT
    heading_step = _wrap_angle(_central_diff(heading) * 2.0) / 2.0
    angular_speed = heading_step / _DT
    angular_acceleration = (
        _wrap_angular_acceleration(_central_diff(heading_step) * 2.0) / 2.0 / (_DT**2)
    )
    return {
        "linear_speed": linear_speed,
        "linear_acceleration": linear_acceleration,
        "angular_speed": angular_speed,
        "angular_acceleration": angular_acceleration,
    }


def _histogram_log_probability(
    histogram,
    logged: Tensor,
    simulated: Tensor,
) -> Tensor:
    num_bins = int(histogram.num_bins)
    minimum = float(histogram.min_val)
    maximum = float(histogram.max_val)
    pseudocount = float(histogram.additive_smoothing_pseudocount)
    edges = torch.linspace(
        minimum,
        maximum,
        num_bins + 1,
        dtype=torch.float32,
        device=simulated.device,
    )

    simulated_values = torch.nan_to_num(
        simulated.clamp(minimum, maximum),
        nan=maximum,
        posinf=maximum,
        neginf=minimum,
    )
    simulated_bins = torch.bucketize(
        simulated_values.contiguous(), edges[1:-1], right=True
    )
    counts = torch.zeros(
        (simulated.shape[0], num_bins),
        dtype=torch.float32,
        device=simulated.device,
    )
    counts.scatter_add_(1, simulated_bins, torch.ones_like(simulated))
    probabilities = counts + pseudocount
    probabilities /= probabilities.sum(dim=-1, keepdim=True)

    logged_values = torch.nan_to_num(
        logged.clamp(minimum, maximum),
        nan=maximum,
        posinf=maximum,
        neginf=minimum,
    )
    logged_bins = torch.bucketize(logged_values.contiguous(), edges[1:-1], right=True)
    return torch.log(probabilities.gather(1, logged_bins))


def _timeseries_log_likelihood(config, logged: Tensor, simulated: Tensor) -> Tensor:
    if bool(config.aggregate_objects):
        raise ValueError("The SIM_AGENTS metric does not aggregate object populations.")
    if not bool(config.independent_timesteps):
        raise ValueError("WOSAC 2025 requires independent_timesteps=true.")
    if not config.HasField("histogram"):
        raise ValueError("WOSAC 2025 time-series features require histograms.")
    rollouts, objects, steps = simulated.shape
    simulated_samples = simulated.permute(1, 0, 2).reshape(objects, rollouts * steps)
    return _histogram_log_probability(config.histogram, logged, simulated_samples)


def _event_log_likelihood(config, logged: Tensor, simulated: Tensor) -> Tensor:
    if not config.HasField("bernoulli"):
        raise ValueError("WOSAC 2025 event features require Bernoulli estimators.")
    pseudocount = float(config.bernoulli.additive_smoothing_pseudocount)
    true_count = simulated.to(torch.float32).sum(dim=0)
    true_probability = (true_count + pseudocount) / (
        simulated.shape[0] + 2.0 * pseudocount
    )
    probability = torch.where(logged, true_probability, 1.0 - true_probability)
    return torch.log(probability)


def _box_corners_xy(states: Tensor, length: Tensor, width: Tensor) -> Tensor:
    half_length = length * 0.5
    half_width = width * 0.5
    local_x = torch.stack(
        (half_length, -half_length, -half_length, half_length), dim=-1
    )
    local_y = torch.stack((half_width, half_width, -half_width, -half_width), dim=-1)
    cosine = torch.cos(states[..., 6]).unsqueeze(-1)
    sine = torch.sin(states[..., 6]).unsqueeze(-1)
    x = local_x * cosine - local_y * sine + states[..., 0].unsqueeze(-1)
    y = local_x * sine + local_y * cosine + states[..., 1].unsqueeze(-1)
    return torch.stack((x, y), dim=-1)


def _gather_vertices(points: Tensor, indices: Tensor) -> Tensor:
    batch = torch.arange(points.shape[0], device=points.device).unsqueeze(-1)
    return points[batch, indices]


def _minkowski_sum(box_a: Tensor, box_b: Tensor) -> Tensor:
    order_a = torch.tensor(
        (0, 0, 1, 1, 2, 2, 3, 3), device=box_a.device, dtype=torch.long
    )
    order_b = torch.tensor(
        (0, 1, 1, 2, 2, 3, 3, 0), device=box_a.device, dtype=torch.long
    )

    def downmost(box: Tensor) -> tuple[Tensor, Tensor]:
        start = box[..., 1].argmin(dim=-1)
        start_point = _gather_vertices(box, start.unsqueeze(-1)).squeeze(1)
        end_point = _gather_vertices(box, ((start + 1) % 4).unsqueeze(-1)).squeeze(1)
        direction = end_point - start_point
        direction /= torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        return start, direction

    start_a, direction_a = downmost(box_a)
    start_b, direction_b = downmost(box_b)
    condition = (_cross_2d(direction_a, direction_b) >= 0.0).unsqueeze(-1)
    first_a = torch.where(condition, order_b, order_a)
    first_b = torch.where(condition, order_a, order_b)
    indices_a = (first_a + start_a.unsqueeze(-1)) % 4
    indices_b = (first_b + start_b.unsqueeze(-1)) % 4
    return _gather_vertices(box_a, indices_a) + _gather_vertices(box_b, indices_b)


def _signed_distance_from_origin(polygon: Tensor) -> Tensor:
    shifted = torch.cat((polygon[:, 1:], polygon[:, :1]), dim=1)
    edge = shifted - polygon
    edge_length = torch.linalg.vector_norm(edge, dim=-1)
    tangent = edge / edge_length.unsqueeze(-1)
    normal = torch.stack((-tangent[..., 1], tangent[..., 0]), dim=-1)
    vertex_to_origin = -polygon
    signed_perpendicular = (-normal * vertex_to_origin).sum(dim=-1)
    inside = (signed_perpendicular <= 0.0).all(dim=-1)
    projection = (tangent * vertex_to_origin).sum(dim=-1) / edge_length
    on_edge = (projection >= 0.0) & (projection <= 1.0)
    edge_distance = torch.where(
        on_edge,
        signed_perpendicular.abs(),
        torch.full_like(signed_perpendicular, torch.inf),
    )
    vertex_distance = torch.linalg.vector_norm(vertex_to_origin, dim=-1)
    distance = torch.cat((edge_distance, vertex_distance), dim=-1).amin(dim=-1)
    return torch.where(inside, -distance, distance)


def _rounded_box_pair_distance(
    evaluated_states: Tensor,
    all_states: Tensor,
) -> Tensor:
    eval_radius = (
        torch.minimum(evaluated_states[..., 3], evaluated_states[..., 4])
        * _CORNER_ROUNDING_FACTOR
        / 2.0
    )
    all_radius = (
        torch.minimum(all_states[..., 3], all_states[..., 4])
        * _CORNER_ROUNDING_FACTOR
        / 2.0
    )
    eval_corners = _box_corners_xy(
        evaluated_states,
        evaluated_states[..., 3] - 2.0 * eval_radius,
        evaluated_states[..., 4] - 2.0 * eval_radius,
    )
    all_corners = _box_corners_xy(
        all_states,
        all_states[..., 3] - 2.0 * all_radius,
        all_states[..., 4] - 2.0 * all_radius,
    )
    flat_eval = eval_corners.reshape(-1, 4, 2)
    flat_all = all_corners.reshape(-1, 4, 2)
    flat_eval_radius = eval_radius.reshape(-1)
    flat_all_radius = all_radius.reshape(-1)
    chunks = []
    for start in range(0, flat_eval.shape[0], _PAIR_CHUNK):
        stop = min(start + _PAIR_CHUNK, flat_eval.shape[0])
        polygon = _minkowski_sum(flat_eval[start:stop], -flat_all[start:stop])
        distance = _signed_distance_from_origin(polygon)
        chunks.append(
            distance - flat_eval_radius[start:stop] - flat_all_radius[start:stop]
        )
    return torch.cat(chunks).reshape(eval_radius.shape)


def _distance_to_nearest_object(
    states: Tensor,
    valid: Tensor,
    evaluated_indices: Tensor,
) -> Tensor:
    batch, objects, steps, _ = states.shape
    evaluated = states[:, evaluated_indices]
    evaluated_count = evaluated.shape[1]
    evaluated_pairs = evaluated.unsqueeze(2).expand(
        batch, evaluated_count, objects, steps, 7
    )
    all_pairs = states.unsqueeze(1).expand(batch, evaluated_count, objects, steps, 7)
    distances = _rounded_box_pair_distance(evaluated_pairs, all_pairs)
    pair_valid = valid[:, evaluated_indices].unsqueeze(2) & valid.unsqueeze(1)
    self_mask = evaluated_indices.reshape(1, -1, 1, 1) == torch.arange(
        objects, device=states.device
    ).reshape(1, 1, -1, 1)
    distances = torch.where(
        pair_valid & ~self_mask,
        distances,
        torch.full_like(distances, _LARGE_DISTANCE),
    )
    return distances.amin(dim=2)


def _time_to_collision(
    states: Tensor,
    valid: Tensor,
    evaluated_indices: Tensor,
) -> Tensor:
    xy = states[..., :2]
    speed = (
        torch.linalg.vector_norm(
            _central_diff(xy.transpose(-1, -2)).transpose(-1, -2), dim=-1
        )
        / _DT
    )
    boxes = states[..., (0, 1, 3, 4, 6)]
    boxes = boxes.transpose(1, 2)
    valid_by_time = valid.transpose(1, 2)
    evaluated = boxes[:, :, evaluated_indices]
    ego_xy = evaluated[..., :2]
    ego_size = evaluated[..., 2:4]
    ego_yaw = evaluated[..., 4:5]
    ego_speed = speed.transpose(1, 2)[:, :, evaluated_indices]
    other_xy = boxes[..., :2]
    other_size = boxes[..., 2:4]
    other_yaw = boxes[..., 4:5]

    yaw_difference = (other_yaw.unsqueeze(2) - ego_yaw.unsqueeze(3)).abs()
    cosine = yaw_difference.cos()
    sine = yaw_difference.sin()
    other_long_offset = (
        other_size.unsqueeze(2) / 2.0 * torch.cat((cosine, sine), dim=-1).abs()
    ).sum(dim=-1)
    other_lat_offset = (
        other_size.unsqueeze(2) / 2.0 * torch.cat((sine, cosine), dim=-1).abs()
    ).sum(dim=-1)

    relative = other_xy.unsqueeze(2) - ego_xy.unsqueeze(3)
    ego_heading = ego_yaw[..., 0].unsqueeze(-1)
    cos_heading = ego_heading.cos()
    sin_heading = ego_heading.sin()
    relative_x = relative[..., 0] * cos_heading + relative[..., 1] * sin_heading
    relative_y = -relative[..., 0] * sin_heading + relative[..., 1] * cos_heading
    long_distance = (
        relative_x - ego_size[..., 0].unsqueeze(-1) / 2.0 - other_long_offset
    )
    lateral_overlap = (
        relative_y.abs() - ego_size[..., 1].unsqueeze(-1) / 2.0 - other_lat_offset
    )
    yaw = yaw_difference[..., 0]
    following = (
        (long_distance > 0.0)
        & (yaw <= math.radians(75.0))
        & (lateral_overlap < 0.0)
        & ((lateral_overlap < -0.5) | (yaw <= math.radians(10.0)))
    )
    pair_valid = valid_by_time.unsqueeze(2) & following
    masked_distance = long_distance + (~pair_valid).to(torch.float32) * _LARGE_DISTANCE
    ahead_index = masked_distance.argmin(dim=-1)
    distance_ahead = masked_distance.gather(-1, ahead_index.unsqueeze(-1)).squeeze(-1)
    all_speed = speed.transpose(1, 2)
    ahead_speed = (
        all_speed.unsqueeze(2)
        .expand_as(masked_distance)
        .gather(-1, ahead_index.unsqueeze(-1))
        .squeeze(-1)
    )
    relative_speed = ego_speed - ahead_speed
    return torch.where(
        relative_speed > 0.0,
        torch.minimum(
            distance_ahead / relative_speed, torch.full_like(relative_speed, _MAX_TTC)
        ),
        torch.full_like(relative_speed, _MAX_TTC),
    ).transpose(1, 2)


def _signed_distance_to_road(
    points: Tensor,
    gt_scenario: dict,
) -> Tensor:
    starts = gt_scenario["road_start"]
    if starts.numel() == 0:
        raise ValueError("Missing road edges.")
    ends = gt_scenario["road_end"]
    prior_starts = gt_scenario["road_prior_start"]
    prior_ends = gt_scenario["road_prior_end"]
    next_starts = gt_scenario["road_next_start"]
    next_ends = gt_scenario["road_next_end"]
    prior_valid = gt_scenario["road_prior_valid"]
    next_valid = gt_scenario["road_next_valid"]
    convex_before = gt_scenario["road_convex_before"]
    convex_after = gt_scenario["road_convex_after"]
    direction = ends - starts
    stretch = points.new_tensor((1.0, 1.0, _ROAD_Z_STRETCH))
    output = []
    for chunk_start in range(0, points.shape[0], _ROAD_QUERY_CHUNK):
        query = points[chunk_start : chunk_start + _ROAD_QUERY_CHUNK]
        offset = query.unsqueeze(1) - starts.unsqueeze(0)
        denominator = (direction[..., :2] ** 2).sum(dim=-1)
        numerator = (offset[..., :2] * direction[..., :2]).sum(dim=-1)
        rel = torch.where(
            denominator != 0.0,
            numerator / denominator,
            torch.zeros_like(numerator),
        )
        segment_to_point = offset - direction.unsqueeze(0) * rel.clamp(
            0.0, 1.0
        ).unsqueeze(-1)
        distance_3d = torch.linalg.vector_norm(segment_to_point * stretch, dim=-1)
        nearest = distance_3d.argmin(dim=-1)

        selected_start = starts[nearest]
        selected_end = ends[nearest]
        selected_direction = selected_end - selected_start
        selected_offset = query - selected_start
        selected_denominator = (selected_direction[..., :2] ** 2).sum(dim=-1)
        selected_rel = torch.where(
            selected_denominator != 0.0,
            (selected_offset[..., :2] * selected_direction[..., :2]).sum(dim=-1)
            / selected_denominator,
            torch.zeros_like(selected_denominator),
        )
        n = torch.sign(
            _cross_2d(
                selected_offset[..., :2],
                selected_direction[..., :2],
            )
        )
        prior_direction = prior_ends[nearest] - prior_starts[nearest]
        next_direction = next_ends[nearest] - next_starts[nearest]
        n_prior = torch.sign(
            _cross_2d(
                query[..., :2] - prior_starts[nearest, :2],
                prior_direction[..., :2],
            )
        )
        n_next = torch.sign(
            _cross_2d(
                query[..., :2] - next_starts[nearest, :2],
                next_direction[..., :2],
            )
        )
        sign_before = torch.where(
            convex_before[nearest],
            torch.maximum(n, n_prior),
            torch.minimum(n, n_prior),
        )
        sign_after = torch.where(
            convex_after[nearest],
            torch.maximum(n, n_next),
            torch.minimum(n, n_next),
        )
        sign = torch.where(
            (selected_rel < 0.0) & prior_valid[nearest],
            sign_before,
            torch.where(
                (selected_rel > 1.0) & next_valid[nearest],
                sign_after,
                n,
            ),
        )
        closest = selected_offset - selected_direction * selected_rel.clamp(
            0.0, 1.0
        ).unsqueeze(-1)
        output.append(sign * torch.linalg.vector_norm(closest[..., :2], dim=-1))
    return torch.cat(output)


def _distance_to_road_edge(
    states: Tensor,
    valid: Tensor,
    evaluated_indices: Tensor,
    gt_scenario: dict,
) -> Tensor:
    evaluated = states[:, evaluated_indices]
    xy_corners = _box_corners_xy(evaluated, evaluated[..., 3], evaluated[..., 4])
    bottom_z = (evaluated[..., 2] - evaluated[..., 5] / 2.0).unsqueeze(-1)
    corners = torch.cat(
        (xy_corners, bottom_z.expand(*bottom_z.shape[:-1], 4).unsqueeze(-1)),
        dim=-1,
    )
    shape = corners.shape[:-1]
    signed = _signed_distance_to_road(corners.reshape(-1, 3), gt_scenario).reshape(
        shape
    )
    distance = signed.amax(dim=-1)
    eval_valid = valid[:, evaluated_indices]
    return torch.where(
        eval_valid, distance, torch.full_like(distance, -_LARGE_DISTANCE)
    )


def _nearest_lane_id(points: Tensor, gt_scenario: dict) -> Tensor:
    starts = gt_scenario["lane_start"][..., :2]
    if starts.numel() == 0:
        return torch.full(
            (points.shape[0],), -1, dtype=torch.int64, device=points.device
        )
    ends = gt_scenario["lane_end"][..., :2]
    direction = ends - starts
    denominator = (direction * direction).sum(dim=-1)
    output = []
    for chunk_start in range(0, points.shape[0], _ROAD_QUERY_CHUNK):
        query = points[chunk_start : chunk_start + _ROAD_QUERY_CHUNK]
        offset = query.unsqueeze(1) - starts.unsqueeze(0)
        numerator = (offset * direction).sum(dim=-1)
        rel = torch.where(
            denominator != 0.0,
            numerator / denominator,
            torch.zeros_like(numerator),
        )
        distance = torch.linalg.vector_norm(
            offset + direction * rel.clamp(0.0, 1.0).unsqueeze(-1),
            dim=-1,
        )
        nearest = distance.argmin(dim=-1)
        output.append(gt_scenario["lane_segment_id"][nearest])
    return torch.cat(output)


def _traffic_light_violation(
    states: Tensor,
    valid: Tensor,
    evaluated_indices: Tensor,
    gt_scenario: dict,
    start: int,
) -> Tensor:
    evaluated_xy = states[:, evaluated_indices, :, :2]
    evaluated_valid = valid[:, evaluated_indices]
    batch, objects, steps, _ = evaluated_xy.shape
    if gt_scenario["lane_start"].numel() == 0:
        return torch.zeros(
            (batch, objects, steps), dtype=torch.bool, device=states.device
        )
    current_lane = _nearest_lane_id(evaluated_xy.reshape(-1, 2), gt_scenario).reshape(
        batch, objects, steps
    )
    stop = gt_scenario["signal_stop"][start : start + steps]
    fence_start = gt_scenario["signal_fence_start"][start : start + steps]
    fence_end = gt_scenario["signal_fence_end"][start : start + steps]
    signal_lane = gt_scenario["signal_lane"][start : start + steps]
    signal_state = gt_scenario["signal_state"][start : start + steps]
    signal_lane_valid = gt_scenario["signal_lane_valid"][start : start + steps]
    direction = fence_end - fence_start
    denominator = (direction * direction).sum(dim=-1)
    stop_offset = stop - fence_start
    stop_rel = torch.where(
        denominator != 0.0,
        (stop_offset * direction).sum(dim=-1) / denominator,
        torch.zeros_like(denominator),
    )
    object_offset = evaluated_xy.unsqueeze(-2) - fence_start.reshape(1, 1, steps, -1, 2)
    object_rel = torch.where(
        denominator.reshape(1, 1, steps, -1) != 0.0,
        (object_offset * direction.reshape(1, 1, steps, -1, 2)).sum(dim=-1)
        / denominator.reshape(1, 1, steps, -1),
        torch.zeros_like(object_offset[..., 0]),
    )
    behind = object_rel < stop_rel.reshape(1, 1, steps, -1)
    ahead = object_rel > stop_rel.reshape(1, 1, steps, -1)
    crossed = torch.zeros_like(behind)
    crossed[:, :, 1:] = behind[:, :, :-1] & ahead[:, :, 1:]
    lane_match = current_lane.unsqueeze(-1) == signal_lane.reshape(1, 1, steps, -1)
    is_stop = (signal_state == _STOP_SIGNAL_STATES[0]) | (
        signal_state == _STOP_SIGNAL_STATES[1]
    )
    return (
        evaluated_valid.unsqueeze(-1)
        & lane_match
        & is_stop.reshape(1, 1, steps, -1)
        & signal_lane_valid.reshape(1, 1, steps, -1)
        & crossed
    ).any(dim=-1)


def _evaluation_indices(object_ids: Tensor, evaluated_ids: Tensor) -> Tensor:
    lookup = {int(value): index for index, value in enumerate(object_ids.tolist())}
    return torch.tensor(
        [lookup[int(value)] for value in evaluated_ids.tolist()],
        dtype=torch.long,
        device=object_ids.device,
    )


def _align_simulated_states(gt_scenario: dict, scenario_rollouts: dict) -> Tensor:
    rollout_ids = scenario_rollouts["agent_id"].to(torch.int64)
    lookup = {int(value): index for index, value in enumerate(rollout_ids.tolist())}
    order = [lookup[int(value)] for value in gt_scenario["object_id"].tolist()]
    return scenario_rollouts["simulated_states"][:, order].to(torch.float32)


def _build_trajectories(
    gt_scenario: dict, predicted: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    current = int(gt_scenario["current_time_index"])
    logged = gt_scenario["logged_states"]
    logged_valid = gt_scenario["logged_valid"]
    rollouts = predicted.shape[0]
    objects = logged.shape[0]
    if predicted.shape[2] != _FUTURE_STEPS:
        raise ValueError(
            f"Expected {_FUTURE_STEPS} simulated steps, got {predicted.shape[2]}."
        )

    current_size = logged[:, current, 3:6]
    sim_states = logged.new_empty((rollouts, objects, _FUTURE_STEPS + 1, 7))
    sim_states[:, :, 0] = logged[:, current]
    sim_states[:, :, 1:, :3] = predicted[..., :3]
    sim_states[:, :, 1:, 3:6] = current_size.reshape(1, objects, 1, 3)
    sim_states[:, :, 1:, 6] = predicted[..., 3]

    log_states = logged[:, current : current + _FUTURE_STEPS + 1].unsqueeze(0).clone()
    log_states[..., 3:6] = current_size.reshape(1, objects, 1, 3)

    sim_valid = torch.ones(
        (rollouts, objects, _FUTURE_STEPS + 1),
        dtype=torch.bool,
        device=logged.device,
    )
    sim_valid[:, :, 0] = logged_valid[:, current]
    log_valid = logged_valid[:, current : current + _FUTURE_STEPS + 1].unsqueeze(0)

    sim_kinematics = logged.new_empty((rollouts, objects, _FUTURE_STEPS + 2, 4))
    sim_kinematics[:, :, :2, :3] = logged[:, current - 1 : current + 1, :3]
    sim_kinematics[:, :, :2, 3] = logged[:, current - 1 : current + 1, 6]
    sim_kinematics[:, :, 2:] = predicted
    log_kinematics = torch.cat(
        (
            logged[:, current - 1 : current + _FUTURE_STEPS + 1, :3],
            logged[:, current - 1 : current + _FUTURE_STEPS + 1, 6:7],
        ),
        dim=-1,
    ).unsqueeze(0)
    return (
        sim_states,
        log_states,
        sim_valid,
        log_valid,
        sim_kinematics,
        log_kinematics,
    )


def _average_with_validity(value: Tensor, valid: Tensor) -> Tensor:
    return (
        torch.where(valid, value, torch.zeros_like(value)).sum()
        / valid.to(torch.float32).sum()
    )


def _likelihood_from_timeseries(
    config, logged: Tensor, simulated: Tensor, valid: Tensor
) -> Tensor:
    log_probability = _timeseries_log_likelihood(config, logged, simulated)
    return torch.exp(_average_with_validity(log_probability, valid))


def _event_likelihood(config, logged: Tensor, simulated: Tensor) -> Tensor:
    return torch.exp(_event_log_likelihood(config, logged, simulated).mean())


def _metametric(config, metrics: dict[str, Tensor]) -> Tensor:
    result = metrics["linear_speed_likelihood"].new_tensor(0.0)
    for name in (
        "linear_speed",
        "linear_acceleration",
        "angular_speed",
        "angular_acceleration",
        "distance_to_nearest_object",
        "collision_indication",
        "time_to_collision",
        "distance_to_road_edge",
        "offroad_indication",
        "traffic_light_violation",
    ):
        result = (
            result
            + float(getattr(config, name).metametric_weight)
            * metrics[f"{name}_likelihood"]
        )
    return result


@torch.no_grad()
def compute_vehicle_rollout_validity(
    gt_scenario: dict,
    scenario_rollouts: dict,
) -> dict[str, Tensor]:
    """Return the vehicle-validity gate without changing any WOSAC scores.

    Output rows follow ``gt_scenario["object_id"]``: ``valid_rollouts``,
    ``collision`` and ``offroad_status_flip`` have shape ``[n_rollout, n_gt]``;
    ``validity_known`` has shape ``[n_gt]``. A current-valid vehicle is invalid
    if it collides at any logged-valid future step or changes off-road status
    between adjacent logged-valid steps in the current-plus-80-step window.
    Non-vehicles are not gated. All current-valid GT tracks remain collision
    neighbors, including pedestrians and cyclists.

    An incomplete prediction population cannot establish collision validity:
    in that case every row is unknown rather than treating missing neighbors
    as absent. Rows invalid at the current step are also unknown.
    """
    logged = gt_scenario["logged_states"]
    device = logged.device
    object_ids = gt_scenario["object_id"].detach().to(device=device, dtype=torch.long)
    rollout_ids = (
        scenario_rollouts["agent_id"].detach().to(device=device, dtype=torch.long)
    )
    predicted = (
        scenario_rollouts["simulated_states"]
        .detach()
        .to(device=device, dtype=torch.float32)
    )
    if predicted.ndim != 4 or predicted.shape[-1] != 4:
        raise ValueError(
            "simulated_states must have shape [n_rollout, n_agent, 80, 4]."
        )
    if predicted.shape[1] != rollout_ids.numel() or predicted.shape[2] != _FUTURE_STEPS:
        raise ValueError(
            "simulated_states must match agent_id and contain 80 future steps."
        )
    if rollout_ids.unique().numel() != rollout_ids.numel():
        raise ValueError("agent_id must be unique within one scenario.")

    n_rollout = int(predicted.shape[0])
    n_gt = int(object_ids.numel())
    valid_rollouts = torch.zeros((n_rollout, n_gt), dtype=torch.bool, device=device)
    validity_known = torch.zeros(n_gt, dtype=torch.bool, device=device)
    collision = torch.zeros_like(valid_rollouts)
    offroad_status_flip = torch.zeros_like(valid_rollouts)
    output = {
        "object_id": object_ids,
        "valid_rollouts": valid_rollouts,
        "validity_known": validity_known,
        "collision": collision,
        "offroad_status_flip": offroad_status_flip,
    }
    current = int(gt_scenario["current_time_index"])
    current_valid = gt_scenario["logged_valid"][:, current].to(
        device=device, dtype=torch.bool
    )
    current_indices = torch.nonzero(current_valid, as_tuple=False).flatten()
    if current_indices.numel() == 0 or n_rollout == 0:
        return output

    lookup = {int(value): index for index, value in enumerate(rollout_ids.tolist())}
    current_ids = object_ids[current_indices].tolist()
    if any(int(value) not in lookup for value in current_ids):
        return output
    alignment = torch.tensor(
        [lookup[int(value)] for value in current_ids], dtype=torch.long, device=device
    )
    validity_known[current_indices] = True
    valid_rollouts[:, current_indices] = True
    current_types = gt_scenario["object_type"][current_indices]
    vehicle_indices = torch.nonzero(
        current_types == _VEHICLE_TYPE, as_tuple=False
    ).flatten()
    if vehicle_indices.numel() == 0:
        return output

    # Reuse the scorer's frozen current-size boxes and logged-validity policy.
    current_gt = dict(gt_scenario)
    current_gt["logged_states"] = logged.detach()[current_indices]
    current_gt["logged_valid"] = gt_scenario["logged_valid"].detach()[current_indices]
    sim_states, _, sim_valid, log_valid, _, _ = _build_trajectories(
        current_gt, predicted[:, alignment]
    )
    collision_chunks = []
    # Selecting independent query rows in chunks bounds temporary corner arrays.
    for start in range(0, int(vehicle_indices.numel()), 32):
        query_indices = vehicle_indices[start : start + 32]
        nearest = _distance_to_nearest_object(
            sim_states[:, :, 1:], sim_valid[:, :, 1:], query_indices
        )
        query_valid = log_valid[:, query_indices, 1:]
        collision_chunks.append(((nearest < 0.0) & query_valid).any(dim=-1))
    vehicle_collision = torch.cat(collision_chunks, dim=1)

    road_status = (
        _distance_to_road_edge(sim_states, sim_valid, vehicle_indices, current_gt) > 0.0
    )
    step_valid = log_valid[:, vehicle_indices]
    adjacent_valid = step_valid[:, :, 1:] & step_valid[:, :, :-1]
    vehicle_flip = (
        (road_status[:, :, 1:] != road_status[:, :, :-1]) & adjacent_valid
    ).any(dim=-1)
    vehicle_gt_indices = current_indices[vehicle_indices]
    collision[:, vehicle_gt_indices] = vehicle_collision
    offroad_status_flip[:, vehicle_gt_indices] = vehicle_flip
    valid_rollouts[:, vehicle_gt_indices] = ~(vehicle_collision | vehicle_flip)
    return output


def compute_scenario_metrics_for_bundle(
    config,
    gt_scenario: dict,
    scenario_rollouts: dict,
    version,
) -> dict[str, float]:
    """Compute all WOSAC 2025 scalar metrics for one scenario."""
    if str(version) != "2025":
        raise ValueError(f"Only WOSAC 2025 is supported, got {version!r}.")
    predicted = _align_simulated_states(gt_scenario, scenario_rollouts)
    evaluated_indices = _evaluation_indices(
        gt_scenario["object_id"], gt_scenario["evaluated_object_id"]
    )
    (
        sim_states,
        log_states,
        sim_valid,
        log_valid,
        sim_kinematics,
        log_kinematics,
    ) = _build_trajectories(gt_scenario, predicted)
    log_future_valid = log_valid[0, evaluated_indices, 1:]
    speed_valid = _central_logical_and(log_future_valid)
    acceleration_valid = _central_logical_and(speed_valid)

    simulated_motion = {
        name: value[:, evaluated_indices, 2:]
        for name, value in _kinematic_features(sim_kinematics).items()
    }
    logged_motion = {
        name: value[0, evaluated_indices, 2:]
        for name, value in _kinematic_features(log_kinematics).items()
    }
    metrics: dict[str, Tensor] = {}
    for name, validity in (
        ("linear_speed", speed_valid),
        ("linear_acceleration", acceleration_valid),
        ("angular_speed", speed_valid),
        ("angular_acceleration", acceleration_valid),
    ):
        metrics[f"{name}_likelihood"] = _likelihood_from_timeseries(
            getattr(config, name),
            logged_motion[name],
            simulated_motion[name],
            validity,
        )

    simulated_distance = _distance_to_nearest_object(
        sim_states[:, :, 1:], sim_valid[:, :, 1:], evaluated_indices
    )
    logged_distance = _distance_to_nearest_object(
        log_states[:, :, 1:], log_valid[:, :, 1:], evaluated_indices
    )[0]
    metrics["distance_to_nearest_object_likelihood"] = _likelihood_from_timeseries(
        config.distance_to_nearest_object,
        logged_distance,
        simulated_distance,
        log_future_valid,
    )
    simulated_collision_per_step = simulated_distance < 0.0
    logged_collision_per_step = logged_distance < 0.0
    simulated_collision = torch.where(
        log_future_valid.unsqueeze(0),
        simulated_collision_per_step,
        torch.zeros_like(simulated_collision_per_step),
    ).any(dim=-1)
    logged_collision = torch.where(
        log_future_valid,
        logged_collision_per_step,
        torch.zeros_like(logged_collision_per_step),
    ).any(dim=-1)
    metrics["collision_indication_likelihood"] = _event_likelihood(
        config.collision_indication, logged_collision, simulated_collision
    )

    simulated_ttc = _time_to_collision(sim_states, sim_valid, evaluated_indices)[
        :, :, 1:
    ]
    logged_ttc = _time_to_collision(log_states, log_valid, evaluated_indices)[0, :, 1:]
    is_vehicle = gt_scenario["object_type"][evaluated_indices] == _VEHICLE_TYPE
    ttc_valid = log_future_valid & is_vehicle.unsqueeze(-1)
    metrics["time_to_collision_likelihood"] = _likelihood_from_timeseries(
        config.time_to_collision, logged_ttc, simulated_ttc, ttc_valid
    )

    simulated_road = _distance_to_road_edge(
        sim_states[:, :, 1:],
        sim_valid[:, :, 1:],
        evaluated_indices,
        gt_scenario,
    )
    logged_road = _distance_to_road_edge(
        log_states[:, :, 1:],
        log_valid[:, :, 1:],
        evaluated_indices,
        gt_scenario,
    )[0]
    metrics["distance_to_road_edge_likelihood"] = _likelihood_from_timeseries(
        config.distance_to_road_edge,
        logged_road,
        simulated_road,
        log_future_valid,
    )
    simulated_offroad_per_step = simulated_road > 0.0
    logged_offroad_per_step = logged_road > 0.0
    simulated_offroad = torch.where(
        log_future_valid.unsqueeze(0),
        simulated_offroad_per_step,
        torch.zeros_like(simulated_offroad_per_step),
    ).any(dim=-1)
    logged_offroad = torch.where(
        log_future_valid,
        logged_offroad_per_step,
        torch.zeros_like(logged_offroad_per_step),
    ).any(dim=-1)
    metrics["offroad_indication_likelihood"] = _event_likelihood(
        config.offroad_indication, logged_offroad, simulated_offroad
    )

    current = int(gt_scenario["current_time_index"])
    simulated_traffic = _traffic_light_violation(
        sim_states, sim_valid, evaluated_indices, gt_scenario, current
    )[:, :, 1:]
    logged_traffic = _traffic_light_violation(
        log_states, log_valid, evaluated_indices, gt_scenario, current
    )[0, :, 1:]
    traffic_valid = log_future_valid & is_vehicle.unsqueeze(-1)
    simulated_traffic_event = (simulated_traffic & traffic_valid.unsqueeze(0)).any(
        dim=-1
    )
    logged_traffic_event = (logged_traffic & traffic_valid).any(dim=-1)
    metrics["traffic_light_violation_likelihood"] = _event_likelihood(
        config.traffic_light_violation,
        logged_traffic_event,
        simulated_traffic_event,
    )

    logged_future = gt_scenario["logged_states"][
        :, current + 1 : current + 1 + _FUTURE_STEPS, :3
    ]
    displacement = torch.linalg.vector_norm(
        predicted[:, evaluated_indices, :, :3]
        - logged_future[evaluated_indices].unsqueeze(0),
        dim=-1,
    )
    object_valid_steps = (
        gt_scenario["logged_valid"][evaluated_indices].to(torch.float32).sum(dim=-1)
    )
    ade = torch.where(
        log_future_valid.unsqueeze(0),
        displacement,
        torch.zeros_like(displacement),
    ).sum(dim=-1) / object_valid_steps.unsqueeze(0)
    metrics["average_displacement_error"] = ade.mean()
    metrics["min_average_displacement_error"] = ade.mean(dim=-1).amin()
    metrics["simulated_collision_rate"] = simulated_collision.to(torch.float32).mean()
    metrics["simulated_offroad_rate"] = simulated_offroad.to(torch.float32).mean()
    traffic_for_rate = torch.where(
        log_future_valid.unsqueeze(0),
        simulated_traffic,
        torch.zeros_like(simulated_traffic),
    ).any(dim=-1)
    metrics["simulated_traffic_light_violation_rate"] = traffic_for_rate.to(
        torch.float32
    ).mean()
    metrics["metametric"] = _metametric(config, metrics)
    return {
        "scenario_id": str(gt_scenario["scenario_id"]),
        **{name: float(value.item()) for name, value in metrics.items()},
    }


def _weighted_bucket(config, metrics, names: Iterable[str]) -> float:
    weighted, total = 0.0, 0.0
    for name in names:
        weight = float(getattr(config, name).metametric_weight)
        weighted += weight * float(getattr(metrics, f"{name}_likelihood"))
        total += weight
    return weighted / total


def aggregate_metrics_to_buckets(
    config,
    mean_metrics,
) -> sim_agents_metrics_pb2.SimAgentsBucketedMetrics:
    """Aggregate mean scenario metrics into the public WOSAC buckets."""
    return sim_agents_metrics_pb2.SimAgentsBucketedMetrics(
        realism_meta_metric=float(mean_metrics.metametric),
        kinematic_metrics=_weighted_bucket(
            config,
            mean_metrics,
            (
                "linear_speed",
                "linear_acceleration",
                "angular_speed",
                "angular_acceleration",
            ),
        ),
        interactive_metrics=_weighted_bucket(
            config,
            mean_metrics,
            (
                "distance_to_nearest_object",
                "collision_indication",
                "time_to_collision",
            ),
        ),
        map_based_metrics=_weighted_bucket(
            config,
            mean_metrics,
            (
                "distance_to_road_edge",
                "offroad_indication",
                "traffic_light_violation",
            ),
        ),
        min_ade=float(mean_metrics.min_average_displacement_error),
        simulated_collision_rate=float(mean_metrics.simulated_collision_rate),
        simulated_offroad_rate=float(mean_metrics.simulated_offroad_rate),
        simulated_traffic_light_violation_rate=float(
            mean_metrics.simulated_traffic_light_violation_rate
        ),
    )
