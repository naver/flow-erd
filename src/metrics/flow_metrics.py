# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import tensor
from torchmetrics import Metric

from src.common.geometry import wrap_angle


class WeightedMeanMetric(Metric):
    """Accumulates a weighted scalar mean robustly, including under DDP.

    Takes a scalar value already averaged within each batch, together with
    the actual number of samples it represents, and accumulates both.
    The final result is ``total sum / total count``, so the true sample mean
    is obtained even when the sample count differs across batches.
    """

    def __init__(self) -> None:
        super().__init__()
        self.add_state("sum", default=tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=tensor(0.0), dist_reduce_fx="sum")

    def update(self, value: torch.Tensor, weight: int | float | torch.Tensor) -> None:
        """Accumulate one batch's mean value and sample count.

        Args:
            value: Scalar pre-averaged within the batch. Shape is ``[]``.
            weight: Actual number of samples the value represents. Shape is ``[]`` or a Python number.
        """
        weight_tensor = value.detach().new_tensor(float(weight))
        self.sum += value.detach() * weight_tensor
        self.count += weight_tensor

    def compute(self) -> torch.Tensor:
        """Return the accumulated mean over all samples.

        Returns:
            torch.Tensor: Scalar mean over all samples.
        """
        if self.count.item() == 0:
            return self.sum * 0.0
        return self.sum / self.count


def _validate_future_mask(value: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor | None:
    """Validate the future-step mask shape and return it as a bool tensor.

    Args:
        value: Reference tensor to check the mask against. Shape is ``[n_anchor, n_future, ...]``.
        valid_mask: Future steps to include in the loss or metric.
            Shape is ``[n_anchor, n_future]``. If None, all steps are used.

    Returns:
        torch.Tensor | None: Bool mask on the same device as the reference tensor.
    """
    if valid_mask is None:
        return None
    if tuple(valid_mask.shape) != tuple(value.shape[:2]):
        raise ValueError(
            "valid_mask shape must match the first two dimensions of value: "
            f"expected={tuple(value.shape[:2])}, actual={tuple(valid_mask.shape)}."
        )
    return valid_mask.to(device=value.device, dtype=torch.bool)


def _masked_step_mean(step_value: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    """Average per-step values only where the mask is set.

    Args:
        step_value: Per-step error. Shape is ``[n_anchor, n_future]``.
        valid_mask: Steps to include in the mean. Shape is ``[n_anchor, n_future]``.

    Returns:
        torch.Tensor: Scalar mean over the masked-in steps only.
    """
    if step_value.numel() == 0:
        return step_value.new_zeros(())
    if valid_mask is None:
        return step_value.mean()
    mask = _validate_future_mask(value=step_value, valid_mask=valid_mask)
    if mask is None:
        return step_value.mean()
    if not bool(mask.any().item()):
        return step_value.sum() * 0.0
    mask_float = mask.to(dtype=step_value.dtype)
    return (step_value * mask_float).sum() / mask_float.sum().clamp_min(1.0)


def flow_matching_loss(
    flow_pred_norm: torch.Tensor,
    flow_target_norm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the flow matching loss over valid future steps.

    Args:
        flow_pred_norm: Model-predicted normalized future.
            Shape is ``[n_anchor, n_future, 4]``.
        flow_target_norm: Ground-truth normalized future.
            Shape is ``[n_anchor, n_future, 4]``.
        valid_mask: Future steps to include in the loss.
            Shape is ``[n_anchor, n_future]``. If None, all steps are used.

    Returns:
        torch.Tensor: Scalar mean MSE loss.
    """
    if flow_pred_norm.numel() == 0:
        return flow_pred_norm.sum() * 0.0
    if valid_mask is None:
        return F.mse_loss(flow_pred_norm, flow_target_norm)

    mask = _validate_future_mask(value=flow_pred_norm, valid_mask=valid_mask)
    if mask is None:
        return F.mse_loss(flow_pred_norm, flow_target_norm)
    if not bool(mask.any().item()):
        return flow_pred_norm.sum() * 0.0

    # squared_error: [n_anchor, n_future, 4]
    squared_error = (flow_pred_norm - flow_target_norm).square()
    mask_float = mask.to(dtype=squared_error.dtype)
    denom = mask_float.sum().clamp_min(1.0) * squared_error.shape[-1]
    return (squared_error * mask_float.unsqueeze(-1)).sum() / denom


def ade_future(
    pred_clean_norm: torch.Tensor,
    target_clean_norm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the mean future position error using valid steps only.

    Args:
        pred_clean_norm: Model-generated normalized future. Shape is ``[n_anchor, n_future, 4]``.
        target_clean_norm: Ground-truth normalized future. Shape is ``[n_anchor, n_future, 4]``.
        valid_mask: Future steps to include in the mean. Shape is ``[n_anchor, n_future]``.

    Returns:
        torch.Tensor: Scalar mean position error.
    """
    if pred_clean_norm.numel() == 0:
        return pred_clean_norm.new_zeros(())
    # diff_xy: [n_anchor, n_future, 2]
    diff_xy = (pred_clean_norm[..., :2] - target_clean_norm[..., :2]) * 20.0
    # step_error: [n_anchor, n_future]
    step_error = torch.norm(diff_xy, dim=-1)
    return _masked_step_mean(step_value=step_error, valid_mask=valid_mask)


def fde_future(
    pred_clean_norm: torch.Tensor,
    target_clean_norm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the position error at each anchor's last valid future step.

    Args:
        pred_clean_norm: Model-generated normalized future. Shape is ``[n_anchor, n_future, 4]``.
        target_clean_norm: Ground-truth normalized future. Shape is ``[n_anchor, n_future, 4]``.
        valid_mask: Future-step mask used to pick the last step.
            Shape is ``[n_anchor, n_future]``. If None, the last step of the full window is used.

    Returns:
        torch.Tensor: Scalar position error at the last valid future step.
    """
    if pred_clean_norm.numel() == 0:
        return pred_clean_norm.new_zeros(())
    if valid_mask is None:
        diff_xy = (pred_clean_norm[:, -1, :2] - target_clean_norm[:, -1, :2]) * 20.0
        return torch.norm(diff_xy, dim=-1).mean()

    mask = _validate_future_mask(value=pred_clean_norm, valid_mask=valid_mask)
    if mask is None:
        diff_xy = (pred_clean_norm[:, -1, :2] - target_clean_norm[:, -1, :2]) * 20.0
        return torch.norm(diff_xy, dim=-1).mean()
    valid_step_count = mask.long().sum(dim=1)
    sample_mask = valid_step_count > 0
    if not bool(sample_mask.any().item()):
        return pred_clean_norm.sum() * 0.0

    last_index = valid_step_count[sample_mask] - 1
    gather_index = last_index.view(-1, 1, 1).expand(-1, 1, 2)
    # pred_last_xy: [n_valid_anchor, 2]
    pred_last_xy = pred_clean_norm[sample_mask, :, :2].gather(dim=1, index=gather_index).squeeze(1)
    # target_last_xy: [n_valid_anchor, 2]
    target_last_xy = target_clean_norm[sample_mask, :, :2].gather(dim=1, index=gather_index).squeeze(1)
    diff_xy = (pred_last_xy - target_last_xy) * 20.0
    return torch.norm(diff_xy, dim=-1).mean()


def yaw_ade_future(
    pred_clean_norm: torch.Tensor,
    target_clean_norm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the mean heading error over the full future window, in degrees.

    Args:
        pred_clean_norm: Model-generated normalized future.
            Shape is ``[n_anchor, n_future, 4]``.
        target_clean_norm: Ground-truth normalized future.
            Shape is ``[n_anchor, n_future, 4]``.
        valid_mask: Future steps to include in the mean. Shape is ``[n_anchor, n_future]``.

    Returns:
        torch.Tensor: Scalar mean heading error in degrees.
    """
    if pred_clean_norm.numel() == 0:
        return pred_clean_norm.new_zeros(())
    pred_head = torch.atan2(pred_clean_norm[..., 3], pred_clean_norm[..., 2])
    target_head = torch.atan2(target_clean_norm[..., 3], target_clean_norm[..., 2])
    diff_head = wrap_angle(pred_head - target_head).abs()
    step_error = diff_head.mul(180.0 / torch.pi)
    return _masked_step_mean(step_value=step_error, valid_mask=valid_mask)


def yaw_fde_future(
    pred_clean_norm: torch.Tensor,
    target_clean_norm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the heading error at each anchor's last valid future step, in degrees.

    Args:
        pred_clean_norm: Model-generated normalized future.
            Shape is ``[n_anchor, n_future, 4]``.
        target_clean_norm: Ground-truth normalized future.
            Shape is ``[n_anchor, n_future, 4]``.
        valid_mask: Future-step mask used to pick the last step.
            Shape is ``[n_anchor, n_future]``. If None, the last step of the full window is used.

    Returns:
        torch.Tensor: Scalar heading error at the last valid future step, in degrees.
    """
    if pred_clean_norm.numel() == 0:
        return pred_clean_norm.new_zeros(())
    if valid_mask is None:
        pred_head = torch.atan2(pred_clean_norm[:, -1, 3], pred_clean_norm[:, -1, 2])
        target_head = torch.atan2(target_clean_norm[:, -1, 3], target_clean_norm[:, -1, 2])
        diff_head = wrap_angle(pred_head - target_head).abs()
        return diff_head.mul(180.0 / torch.pi).mean()

    mask = _validate_future_mask(value=pred_clean_norm, valid_mask=valid_mask)
    if mask is None:
        pred_head = torch.atan2(pred_clean_norm[:, -1, 3], pred_clean_norm[:, -1, 2])
        target_head = torch.atan2(target_clean_norm[:, -1, 3], target_clean_norm[:, -1, 2])
        diff_head = wrap_angle(pred_head - target_head).abs()
        return diff_head.mul(180.0 / torch.pi).mean()
    valid_step_count = mask.long().sum(dim=1)
    sample_mask = valid_step_count > 0
    if not bool(sample_mask.any().item()):
        return pred_clean_norm.sum() * 0.0

    last_index = valid_step_count[sample_mask] - 1
    gather_index = last_index.view(-1, 1, 1).expand(-1, 1, 2)
    # pred_last_heading_vec: [n_valid_anchor, 2]
    pred_last_heading_vec = pred_clean_norm[sample_mask, :, 2:4].gather(dim=1, index=gather_index).squeeze(1)
    # target_last_heading_vec: [n_valid_anchor, 2]
    target_last_heading_vec = target_clean_norm[sample_mask, :, 2:4].gather(dim=1, index=gather_index).squeeze(1)
    pred_head = torch.atan2(pred_last_heading_vec[:, 1], pred_last_heading_vec[:, 0])
    target_head = torch.atan2(target_last_heading_vec[:, 1], target_last_heading_vec[:, 0])
    diff_head = wrap_angle(pred_head - target_head).abs()
    return diff_head.mul(180.0 / torch.pi).mean()


def ade_2s(pred_clean_norm: torch.Tensor, target_clean_norm: torch.Tensor) -> torch.Tensor:
    return ade_future(pred_clean_norm, target_clean_norm)


def fde_2s(pred_clean_norm: torch.Tensor, target_clean_norm: torch.Tensor) -> torch.Tensor:
    return fde_future(pred_clean_norm, target_clean_norm)


def yaw_ade_2s(pred_clean_norm: torch.Tensor, target_clean_norm: torch.Tensor) -> torch.Tensor:
    return yaw_ade_future(pred_clean_norm, target_clean_norm)


def yaw_fde_2s(pred_clean_norm: torch.Tensor, target_clean_norm: torch.Tensor) -> torch.Tensor:
    return yaw_fde_future(pred_clean_norm, target_clean_norm)
