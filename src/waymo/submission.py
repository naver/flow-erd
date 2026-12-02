# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from typing import List

import numpy as np
import torch
from torch import Tensor
from waymo_open_dataset.protos import sim_agents_submission_pb2

_SCENARIO_ID_WIDTH = 16


def _as_numpy(value: Tensor) -> np.ndarray:
    return value.detach().to(device="cpu").numpy()


def _scenario_id_from_row(row: np.ndarray) -> str:
    payload = bytes(int(value) for value in row if int(value) > 0)
    return payload.decode("ascii")


def _agent_offsets(agent_batch: Tensor) -> np.ndarray:
    batch = _as_numpy(agent_batch).astype(np.int64, copy=False)
    counts = np.bincount(batch)
    return np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)))


def get_scenario_rollouts(
    scenario_id: Tensor,
    agent_id: Tensor,
    agent_batch: Tensor,
    pred_traj: Tensor,
    pred_z: Tensor,
    pred_head: Tensor,
) -> List[sim_agents_submission_pb2.ScenarioRollouts]:
    scenario_ids = _as_numpy(scenario_id)
    object_ids = _as_numpy(agent_id)
    xy = _as_numpy(pred_traj)
    z = _as_numpy(pred_z)
    heading = _as_numpy(pred_head)
    offsets = _agent_offsets(agent_batch)

    messages: List[sim_agents_submission_pb2.ScenarioRollouts] = []
    rollout_count = int(xy.shape[1])
    for scenario_index, scenario_row in enumerate(scenario_ids):
        message = sim_agents_submission_pb2.ScenarioRollouts(
            scenario_id=_scenario_id_from_row(scenario_row)
        )
        first = int(offsets[scenario_index])
        stop = int(offsets[scenario_index + 1])
        for rollout_index in range(rollout_count):
            scene = message.joint_scenes.add()
            for agent_index in range(first, stop):
                trajectory = scene.simulated_trajectories.add()
                trajectory.object_id = int(object_ids[agent_index])
                trajectory.center_x.extend(xy[agent_index, rollout_index, :, 0])
                trajectory.center_y.extend(xy[agent_index, rollout_index, :, 1])
                trajectory.center_z.extend(z[agent_index, rollout_index])
                trajectory.heading.extend(heading[agent_index, rollout_index])
        messages.append(message)

    return messages


def get_scenario_id_int_tensor(
    scenario_id: List[str],
    device: torch.device,
) -> Tensor:
    rows = []
    for value in scenario_id:
        encoded = value.encode("ascii")
        if len(encoded) > _SCENARIO_ID_WIDTH:
            raise ValueError(
                f"Scenario id {value!r} is longer than the supported "
                f"{_SCENARIO_ID_WIDTH} bytes."
            )
        rows.append([*encoded, *([0] * (_SCENARIO_ID_WIDTH - len(encoded)))])
    return torch.tensor(rows, dtype=torch.uint8, device=device)
