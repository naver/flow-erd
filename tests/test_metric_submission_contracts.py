# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import hashlib

import pytest
import torch

from src.metrics.min_ade import minADE
from src.waymo.submission import (
    get_scenario_id_int_tensor,
    get_scenario_rollouts,
)


def test_minade_contract() -> None:
    pred = torch.zeros((2, 2, 3, 2), dtype=torch.float32)
    pred[0, 0, :, 0] = torch.tensor([1.0, 2.0, 99.0])
    pred[0, 1, :, 0] = torch.tensor([2.0, 2.0, 88.0])
    pred[1, 0, :, 0] = torch.tensor([3.0, 77.0, 4.0])
    pred[1, 1, :, 0] = torch.tensor([1.0, 66.0, 1.0])
    target = torch.zeros((2, 3, 2), dtype=torch.float32)
    target_valid = torch.tensor(
        [[True, True, False], [True, False, True]],
        dtype=torch.bool,
    )

    metric = minADE()
    metric.update(pred, target, target_valid)

    assert metric.sum.item() == 2.4999988079071045
    assert metric.count.item() == 2.0
    assert metric.compute().item() == 1.2499994039535522


def test_scenario_id_tensor_contract() -> None:
    result = get_scenario_id_int_tensor(
        ["scene_A", "0123456789abcdef"],
        torch.device("cpu"),
    )

    assert result.dtype == torch.uint8
    assert result.tolist() == [
        [115, 99, 101, 110, 101, 95, 65, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 97, 98, 99, 100, 101, 102],
    ]
    with pytest.raises(ValueError, match="longer than the supported 16 bytes"):
        get_scenario_id_int_tensor(["x" * 17], torch.device("cpu"))


def test_scenario_rollouts_protobuf_contract() -> None:
    scenario_id = get_scenario_id_int_tensor(
        ["scene_A", "0123456789abcdef"],
        torch.device("cpu"),
    )
    agent_id = torch.tensor([101, 102, 201], dtype=torch.int64)
    agent_batch = torch.tensor([0, 0, 1], dtype=torch.int64)
    pred_traj = (
        torch.arange(3 * 2 * 4 * 2, dtype=torch.float32).reshape(3, 2, 4, 2) - 17
    ) / 10
    pred_z = (torch.arange(3 * 2 * 4, dtype=torch.float32).reshape(3, 2, 4) - 9) / 7
    pred_head = (torch.arange(3 * 2 * 4, dtype=torch.float32).reshape(3, 2, 4) - 5) / 13

    messages = get_scenario_rollouts(
        scenario_id=scenario_id,
        agent_id=agent_id,
        agent_batch=agent_batch,
        pred_traj=pred_traj,
        pred_z=pred_z,
        pred_head=pred_head,
    )
    payload = b"".join(
        message.SerializeToString(deterministic=True) for message in messages
    )

    assert [message.scenario_id for message in messages] == [
        "scene_A",
        "0123456789abcdef",
    ]
    assert [len(message.joint_scenes) for message in messages] == [2, 2]
    assert hashlib.sha256(payload).hexdigest() == (
        "437b99743bad6140774f31345c43e6ab0636decb8c39c85f03726010db828206"
    )
