# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

import torch

from src.metrics.wosac_distribution_metrics import WOSACDistributionMetrics


def test_wosac_distribution_metric_logs_cpd_and_ces_for_validation() -> None:
    """Checks that CPD and CES are computed together on a validation batch with GT."""
    metric = WOSACDistributionMetrics(prefix="val_closed")
    current_pos = torch.zeros((2, 2), dtype=torch.float32)
    gt_traj = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 0.0]],
            [[0.0, 1.0], [0.0, 2.0]],
        ],
        dtype=torch.float32,
    )
    pred_traj = torch.stack(
        [
            gt_traj,
            gt_traj + torch.tensor([1.0, 0.0], dtype=torch.float32),
        ],
        dim=1,
    )

    metric.update(
        pred_traj=pred_traj,
        agent_type=torch.tensor([0, 1], dtype=torch.long),
        agent_batch=torch.zeros(2, dtype=torch.long),
        current_pos=current_pos,
        gt_traj=gt_traj,
        gt_valid_mask=torch.ones((2, 2), dtype=torch.bool),
        agent_valid_mask=torch.ones(2, dtype=torch.bool),
    )

    result = metric.compute()
    assert "val_closed/WOSAC-CPD/value" in result
    assert "val_closed/WOSAC-CPD/DPR" not in result
    assert "val_closed/WOSAC-CES/value" in result
    assert torch.isfinite(result["val_closed/WOSAC-CPD/value"])
    assert torch.isfinite(result["val_closed/WOSAC-CES/value"])


def test_wosac_distribution_metric_logs_only_cpd_without_gt() -> None:
    """Checks that only CPD is computed, without CES, on a test batch lacking GT."""
    metric = WOSACDistributionMetrics(prefix="test")
    pred_traj = torch.tensor(
        [
            [
                [[0.0, 0.0], [1.0, 0.0]],
                [[0.0, 0.0], [2.0, 0.0]],
            ]
        ],
        dtype=torch.float32,
    )

    metric.update(
        pred_traj=pred_traj,
        agent_type=torch.zeros(1, dtype=torch.long),
        agent_batch=torch.zeros(1, dtype=torch.long),
    )

    result = metric.compute()
    assert "test/WOSAC-CPD/value" in result
    assert "test/WOSAC-CES/value" not in result
    assert torch.isfinite(result["test/WOSAC-CPD/value"])


def test_wosac_distribution_metrics_uses_fixed_type_scale_without_gt() -> None:
    """With a fixed type scale, test CPD must be normalized by the same scale."""
    metric = WOSACDistributionMetrics(prefix="test", type_scale=[2.0, 1.0, 1.0])

    pred_traj = torch.tensor(
        [
            [
                [[0.0, 0.0]],
                [[2.0, 0.0]],
            ]
        ],
        dtype=torch.float32,
    )
    metric.update(
        pred_traj=pred_traj,
        agent_type=torch.tensor([0]),
        agent_batch=torch.tensor([0]),
        agent_valid_mask=torch.tensor([True]),
    )
    result = metric.compute()

    assert torch.isclose(result["test/WOSAC-CPD/value"], torch.tensor(1.0))


def test_wosac_distribution_metrics_fixed_type_scale_overrides_gt_scale() -> None:
    """A fixed type scale must take precedence over accumulated validation GT scales."""
    metric = WOSACDistributionMetrics(prefix="val_closed", type_scale=[2.0, 1.0, 1.0])

    pred_traj = torch.tensor(
        [
            [
                [[0.0, 0.0]],
                [[2.0, 0.0]],
            ]
        ],
        dtype=torch.float32,
    )
    gt_traj = torch.tensor([[[1.0, 0.0]]], dtype=torch.float32)
    gt_valid_mask = torch.tensor([[True]])
    current_pos = torch.zeros((1, 2), dtype=torch.float32)

    metric.update(
        pred_traj=pred_traj,
        agent_type=torch.tensor([0]),
        agent_batch=torch.tensor([0]),
        current_pos=current_pos,
        gt_traj=gt_traj,
        gt_valid_mask=gt_valid_mask,
        agent_valid_mask=torch.tensor([True]),
    )
    result = metric.compute()

    assert torch.isclose(result["val_closed/WOSAC-CPD/value"], torch.tensor(1.0))
    assert torch.all(metric.scale_count == 0)


def test_wosac_distribution_metrics_falls_back_to_gt_scale_without_fixed_scale() -> None:
    """Without a fixed scale, type scales accumulate from validation GT as before."""
    metric = WOSACDistributionMetrics(prefix="val_closed")

    pred_traj = torch.tensor(
        [
            [
                [[0.0, 0.0]],
                [[2.0, 0.0]],
            ]
        ],
        dtype=torch.float32,
    )
    gt_traj = torch.tensor([[[1.0, 0.0]]], dtype=torch.float32)
    gt_valid_mask = torch.tensor([[True]])
    current_pos = torch.zeros((1, 2), dtype=torch.float32)

    metric.update(
        pred_traj=pred_traj,
        agent_type=torch.tensor([0]),
        agent_batch=torch.tensor([0]),
        current_pos=current_pos,
        gt_traj=gt_traj,
        gt_valid_mask=gt_valid_mask,
        agent_valid_mask=torch.tensor([True]),
    )

    assert metric.scale_count[0] == 1
    assert torch.isclose(metric._compute_type_scale()[0], torch.tensor(1.0, dtype=torch.float64))


def test_wosac_distribution_metrics_rejects_invalid_fixed_type_scale() -> None:
    """An invalid fixed-scale config must fail immediately, not silently fall back."""
    try:
        WOSACDistributionMetrics(prefix="val_closed", type_scale=[1.0, 2.0])
    except ValueError as error:
        assert "type_scale length" in str(error)
    else:
        raise AssertionError("Expected invalid type_scale length to raise ValueError.")

    try:
        WOSACDistributionMetrics(prefix="val_closed", type_scale=[1.0, 0.0, 2.0])
    except ValueError as error:
        assert "finite positive" in str(error)
    else:
        raise AssertionError("Expected non-positive type_scale to raise ValueError.")
