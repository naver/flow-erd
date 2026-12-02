# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import torch
from torch import Tensor
from torchmetrics import Metric


class minADE(Metric):
    """Accumulate best-of-N average displacement error."""

    def __init__(self) -> None:
        Metric.__init__(self)
        initial = torch.tensor(0.0)
        self.add_state("sum", default=initial.clone(), dist_reduce_fx="sum")
        self.add_state("count", default=initial, dist_reduce_fx="sum")

    def update(
        self,
        pred: Tensor,
        target: Tensor,
        target_valid: Tensor,
    ) -> None:
        offsets = pred - target[:, None, :, :]
        step_distance = torch.linalg.vector_norm(offsets, ord=2, dim=-1)
        valid = target_valid[:, None, :]
        rollout_distance = torch.sum(step_distance * valid, dim=-1)
        best_distance = torch.amin(rollout_distance, dim=-1)
        valid_steps = torch.sum(target_valid, dim=-1)

        self.sum.add_(torch.sum(best_distance / (valid_steps + 1.0e-6)))
        self.count.add_(torch.count_nonzero(torch.any(target_valid, dim=-1)))

    def compute(self) -> Tensor:
        return self.sum / self.count
