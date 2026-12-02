# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Sequence

import torch
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.utilities.distributed import gather_all_tensors


_AGENT_TYPE_COUNT = 3
_DEFAULT_EPS = 1.0e-6


def _as_float_tensor(value: Tensor, *, device: torch.device) -> Tensor:
    """Convert the input tensor to a float tensor for computation.

    Args:
        value: Tensor to convert. Shape is preserved.
        device: Device to place the result on.

    Returns:
        Tensor: ``float32`` tensor with the same shape as the input.
    """
    return value.detach().to(device=device, dtype=torch.float32)


def _as_bool_tensor(value: Tensor, *, device: torch.device) -> Tensor:
    """Convert the input tensor to a boolean tensor.

    Args:
        value: Tensor to convert. Shape is preserved.
        device: Device to place the result on.

    Returns:
        Tensor: ``bool`` tensor with the same shape as the input.
    """
    return value.detach().to(device=device, dtype=torch.bool)


def _as_long_tensor(value: Tensor, *, device: torch.device) -> Tensor:
    """Convert the input tensor to an integer tensor.

    Args:
        value: Tensor to convert. Shape is preserved.
        device: Device to place the result on.

    Returns:
        Tensor: ``long`` tensor with the same shape as the input.
    """
    return value.detach().to(device=device, dtype=torch.long)


def _safe_cat_state(
    value: Tensor | Iterable[Tensor],
    *,
    device: torch.device,
    empty_shape: tuple[int, ...],
) -> Tensor:
    """Concatenate a TorchMetrics list state into a single tensor.

    Args:
        value: A tensor or a list of tensors, concatenated along the first dim.
        device: Device to place the result on.
        empty_shape: Shape of the empty tensor to create when no values are stored.

    Returns:
        Tensor: Tensor concatenated along the first dimension.
    """
    if isinstance(value, Tensor):
        return value.to(device=device)

    tensors = [tensor.to(device=device) for tensor in value if isinstance(tensor, Tensor)]
    if not tensors:
        return torch.zeros(empty_shape, dtype=torch.float64, device=device)
    return torch.cat(tensors, dim=0)


def _sum_square_by_type(
    square_distance: Tensor,
    valid_mask: Tensor,
    agent_type: Tensor,
    *,
    num_agent_types: int,
) -> Tensor:
    """Compute the sum of squared distances per agent type.

    Args:
        square_distance: Squared distance per agent and future step.
            Shape ``[n_agent, n_step]``.
        valid_mask: Whether each position enters the computation.
            Shape ``[n_agent, n_step]``.
        agent_type: Agent type. 0=vehicle, 1=pedestrian, 2=cyclist.
            Shape ``[n_agent]``.
        num_agent_types: Number of supported agent types.

    Returns:
        Tensor: Sum of squared distances per type. Shape ``[num_agent_types]``.
    """
    weighted_square = torch.where(
        valid_mask,
        square_distance,
        torch.zeros_like(square_distance),
    )
    sums = []
    for type_index in range(num_agent_types):
        type_mask = agent_type == type_index
        if bool(type_mask.any()):
            sums.append(weighted_square[type_mask].sum(dtype=torch.float64))
        else:
            sums.append(torch.zeros((), dtype=torch.float64, device=square_distance.device))
    return torch.stack(sums, dim=0)


def _trim_prediction_and_gt(
    pred_traj: Tensor,
    gt_traj: Optional[Tensor],
    gt_valid_mask: Optional[Tensor],
) -> tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    """Trim prediction and GT to a common future length.

    Args:
        pred_traj: Predicted future positions.
            Shape ``[n_agent, n_rollout, n_step_pred, 2]``.
        gt_traj: GT future positions. If given, shape
            ``[n_agent, n_step_gt, 2]``.
        gt_valid_mask: GT future valid mask. If given, shape
            ``[n_agent, n_step_gt]``.

    Returns:
        tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
            Prediction, GT, and valid mask trimmed to matching future length.
    """
    if gt_traj is None or gt_valid_mask is None:
        return pred_traj, gt_traj, gt_valid_mask

    n_step = min(int(pred_traj.shape[2]), int(gt_traj.shape[1]), int(gt_valid_mask.shape[1]))
    return pred_traj[:, :, :n_step], gt_traj[:, :n_step], gt_valid_mask[:, :n_step]


def _compute_pair_square_summaries(
    pred_traj: Tensor,
    valid_mask: Tensor,
    agent_type: Tensor,
    *,
    num_agent_types: int,
) -> tuple[Tensor, Tensor]:
    """Accumulate squared distances between rollout pairs within one scenario.

    Args:
        pred_traj: Predicted positions of one scenario.
            Shape ``[n_agent, n_rollout, n_step, 2]``.
        valid_mask: Agents and steps to include in the computation.
            Shape ``[n_agent, n_step]``.
        agent_type: Agent type. Shape ``[n_agent]``.
        num_agent_types: Number of supported agent types.

    Returns:
        tuple[Tensor, Tensor]:
            First tensor: sum of squared distances per rollout pair and agent type.
            Shape ``[n_pair, num_agent_types]``.
            Second tensor: valid count per rollout pair. Shape ``[n_pair]``.
    """
    n_rollout = int(pred_traj.shape[1])
    n_pair = n_rollout * max(n_rollout - 1, 0) // 2
    pair_sq_by_type = torch.zeros(
        (n_pair, num_agent_types),
        dtype=torch.float64,
        device=pred_traj.device,
    )
    pair_count = torch.zeros((n_pair,), dtype=torch.float64, device=pred_traj.device)

    if n_pair == 0 or int(pred_traj.shape[0]) == 0 or not bool(valid_mask.any()):
        return pair_sq_by_type, pair_count

    valid_count = valid_mask.sum(dtype=torch.float64)
    pair_index = 0
    for first_rollout in range(n_rollout - 1):
        first_traj = pred_traj[:, first_rollout]
        for second_rollout in range(first_rollout + 1, n_rollout):
            diff = first_traj - pred_traj[:, second_rollout]
            square_distance = diff.square().sum(dim=-1)
            pair_sq_by_type[pair_index] = _sum_square_by_type(
                square_distance=square_distance,
                valid_mask=valid_mask,
                agent_type=agent_type,
                num_agent_types=num_agent_types,
            )
            pair_count[pair_index] = valid_count
            pair_index += 1

    return pair_sq_by_type, pair_count


def _compute_vehicle_gated_pair_squares(
    pred_traj: Tensor,
    valid_mask: Tensor,
    agent_type: Tensor,
    agent_rollout_valid_mask: Tensor,
    *,
    num_agent_types: int,
) -> Tensor:
    """Zero violating vehicles' pair energy without renormalizing CPD slots.

    A vehicle contributes only when both rollouts are valid. Pedestrians and
    cyclists keep their full contribution, as in the rebuttal vehicle-only gate.
    The caller retains the original CPD agent-time and rollout-pair counts.
    """
    n_rollout = int(pred_traj.shape[1])
    n_pair = n_rollout * max(n_rollout - 1, 0) // 2
    gated_squares = torch.zeros(
        (n_pair, num_agent_types), dtype=torch.float64, device=pred_traj.device
    )
    exempt = agent_type != 0
    pair_index = 0
    for first_rollout in range(n_rollout - 1):
        for second_rollout in range(first_rollout + 1, n_rollout):
            keep_agent = exempt | (
                agent_rollout_valid_mask[:, first_rollout]
                & agent_rollout_valid_mask[:, second_rollout]
            )
            square_distance = (
                pred_traj[:, first_rollout] - pred_traj[:, second_rollout]
            ).square().sum(dim=-1)
            gated_squares[pair_index] = _sum_square_by_type(
                square_distance=square_distance,
                valid_mask=valid_mask & keep_agent[:, None],
                agent_type=agent_type,
                num_agent_types=num_agent_types,
            )
            pair_index += 1
    return gated_squares


def _compute_gt_square_summaries(
    pred_traj: Tensor,
    gt_traj: Tensor,
    gt_valid_mask: Tensor,
    agent_type: Tensor,
    *,
    num_agent_types: int,
) -> tuple[Tensor, Tensor]:
    """Accumulate squared distances between rollouts and GT.

    Args:
        pred_traj: Predicted positions of one scenario.
            Shape ``[n_agent, n_rollout, n_step, 2]``.
        gt_traj: GT future positions of one scenario.
            Shape ``[n_agent, n_step, 2]``.
        gt_valid_mask: GT positions to include in the computation.
            Shape ``[n_agent, n_step]``.
        agent_type: Agent type. Shape ``[n_agent]``.
        num_agent_types: Number of supported agent types.

    Returns:
        tuple[Tensor, Tensor]:
            First tensor: sum of squared distances per rollout and agent type.
            Shape ``[n_rollout, num_agent_types]``.
            Second tensor: valid count per rollout. Shape ``[n_rollout]``.
    """
    n_rollout = int(pred_traj.shape[1])
    gt_sq_by_type = torch.zeros(
        (n_rollout, num_agent_types),
        dtype=torch.float64,
        device=pred_traj.device,
    )
    gt_count = torch.zeros((n_rollout,), dtype=torch.float64, device=pred_traj.device)

    if int(pred_traj.shape[0]) == 0 or not bool(gt_valid_mask.any()):
        return gt_sq_by_type, gt_count

    valid_count = gt_valid_mask.sum(dtype=torch.float64)
    for rollout_index in range(n_rollout):
        diff = pred_traj[:, rollout_index] - gt_traj
        square_distance = diff.square().sum(dim=-1)
        gt_sq_by_type[rollout_index] = _sum_square_by_type(
            square_distance=square_distance,
            valid_mask=gt_valid_mask,
            agent_type=agent_type,
            num_agent_types=num_agent_types,
        )
        gt_count[rollout_index] = valid_count

    return gt_sq_by_type, gt_count


def _scenario_index_values(agent_batch: Tensor) -> Tensor:
    """Return the sorted scenario indices contained in the batch.

    Args:
        agent_batch: Scenario index each agent belongs to. Shape ``[n_agent]``.

    Returns:
        Tensor: Deduplicated scenario indices. Shape ``[n_scenario]``.
    """
    if agent_batch.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=agent_batch.device)
    return torch.unique(agent_batch, sorted=True)


class WOSACDistributionMetrics(Metric):
    """Accumulate CPD, CES and optional vehicle-gated V-CPD over rollouts."""

    full_state_update = False

    def __init__(
        self,
        prefix: str,
        type_scale: Optional[Sequence[float]] = None,
        eps: float = _DEFAULT_EPS,
        num_agent_types: int = _AGENT_TYPE_COUNT,
    ) -> None:
        """Create the metric accumulation state.

        Args:
            prefix: Name prefix used in W&B and Lightning logs.
            type_scale: Per-agent-type CPD/CES normalization scale. If given,
                this fixed scale takes priority for both validation and test;
                only when unset is the scale computed from validation GT as before.
            eps: Small value to avoid division by zero.
            num_agent_types: Number of agent types. Default is 3 per WOMD preprocessing.
        """
        super().__init__(sync_on_compute=True)
        if num_agent_types <= 0:
            raise ValueError(f"num_agent_types must be positive, got {num_agent_types}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")

        self.prefix = str(prefix).rstrip("/")
        self.eps = float(eps)
        self.num_agent_types = int(num_agent_types)
        self._fixed_type_scale = self._parse_fixed_type_scale(type_scale)

        self.add_state(
            "scale_sq_sum",
            default=torch.zeros(self.num_agent_types, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "scale_count",
            default=torch.zeros(self.num_agent_types, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state("pair_sq_by_type", default=[], dist_reduce_fx="cat")
        self.add_state("pair_count", default=[], dist_reduce_fx="cat")
        self.add_state("gt_sq_by_type", default=[], dist_reduce_fx="cat")
        self.add_state("gt_count", default=[], dist_reduce_fx="cat")
        self.add_state("vcpd_pair_sq_by_type", default=[], dist_reduce_fx="cat")
        self.add_state("vcpd_known", default=[], dist_reduce_fx="cat")

    def _sync_dist(self, dist_sync_fn=gather_all_tensors, process_group=None) -> None:
        """Give empty workers the same state rank and dtype before gathering.

        TorchMetrics 1.4 otherwise substitutes a one-dimensional float tensor
        for an empty list, incompatible with our float64 pair arrays/bool mask.
        The metric's sync context restores local states after computation.
        """
        shapes = {
            "pair_sq_by_type": (0, self.num_agent_types),
            "pair_count": (0,),
            "gt_sq_by_type": (0, self.num_agent_types),
            "gt_count": (0,),
            "vcpd_pair_sq_by_type": (0, self.num_agent_types),
            "vcpd_known": (),
        }
        metadata = torch.zeros((len(shapes), 2), dtype=torch.long, device=self.device)
        for index, (name, trailing) in enumerate(shapes.items()):
            state = getattr(self, name)
            sample = state[0] if isinstance(state, list) and state else state
            if isinstance(sample, Tensor) and sample.ndim == len(trailing) + 1:
                for axis, size in enumerate(sample.shape[1:]):
                    metadata[index, axis] = size
        torch.distributed.all_reduce(
            metadata,
            op=torch.distributed.ReduceOp.MAX,
            group=process_group or self.process_group,
        )
        for index, (name, trailing) in enumerate(shapes.items()):
            state = getattr(self, name)
            if isinstance(state, list) and not state:
                shape = (0,) + tuple(int(v) for v in metadata[index, :len(trailing)])
                dtype = torch.bool if name == "vcpd_known" else torch.float64
                setattr(self, name, [torch.empty(shape, dtype=dtype, device=self.device)])
        super()._sync_dist(dist_sync_fn=dist_sync_fn, process_group=process_group)

    def update(
        self,
        pred_traj: Tensor,
        agent_type: Tensor,
        agent_batch: Tensor,
        current_pos: Optional[Tensor] = None,
        gt_traj: Optional[Tensor] = None,
        gt_valid_mask: Optional[Tensor] = None,
        agent_valid_mask: Optional[Tensor] = None,
        agent_rollout_valid_mask: Optional[Tensor] = None,
        agent_validity_known: Optional[Tensor] = None,
    ) -> None:
        """Accumulate rollouts from one validation or test batch.

        Args:
            pred_traj: Predicted closed-loop future positions.
                Shape ``[n_agent, n_rollout, n_step, 2]``.
            agent_type: Agent type. 0=vehicle, 1=pedestrian, 2=cyclist.
                Shape ``[n_agent]``.
            agent_batch: Scenario index each agent belongs to. Shape ``[n_agent]``.
            current_pos: Simulation start positions. If given, shape ``[n_agent, 2]``.
            gt_traj: GT future positions. Only meaningful for validation; shape
                ``[n_agent, n_step, 2]``.
            gt_valid_mask: GT future valid mask. If given, shape
                ``[n_agent, n_step]``.
            agent_valid_mask: Whether each agent is valid at simulation start.
                If given, shape ``[n_agent]``.
            agent_rollout_valid_mask: Optional per-agent rollout validity from
                the vehicle collision/status-change gate. Shape ``[n_agent, K]``.
                Non-vehicle contributions are never gated.
            agent_validity_known: Whether validity is available for each agent.
                Shape ``[n_agent]``. A scenario is V-CPD-scored only when all
                agents in its original CPD population have known validity.
        """
        if pred_traj.ndim != 4 or int(pred_traj.shape[-1]) != 2:
            raise ValueError(
                "pred_traj must have shape [n_agent, n_rollout, n_step, 2], "
                f"got {tuple(pred_traj.shape)}."
            )
        if agent_rollout_valid_mask is not None:
            expected_shape = tuple(pred_traj.shape[:2])
            if tuple(agent_rollout_valid_mask.shape) != expected_shape:
                raise ValueError(
                    "agent_rollout_valid_mask must have shape [n_agent, n_rollout], "
                    f"expected {expected_shape}, got {tuple(agent_rollout_valid_mask.shape)}."
                )
        elif agent_validity_known is not None:
            raise ValueError("agent_validity_known requires agent_rollout_valid_mask.")
        if agent_validity_known is not None and tuple(agent_validity_known.shape) != (
            int(pred_traj.shape[0]),
        ):
            raise ValueError("agent_validity_known must have shape [n_agent].")
        if pred_traj.shape[0] == 0:
            return

        device = self.scale_sq_sum.device
        pred_traj = _as_float_tensor(pred_traj, device=device)
        agent_type = _as_long_tensor(agent_type, device=device).clamp(0, self.num_agent_types - 1)
        agent_batch = _as_long_tensor(agent_batch, device=device)
        agent_rollout_valid_mask = (
            _as_bool_tensor(agent_rollout_valid_mask, device=device)
            if agent_rollout_valid_mask is not None
            else None
        )
        agent_validity_known = (
            _as_bool_tensor(agent_validity_known, device=device)
            if agent_validity_known is not None
            else torch.ones(pred_traj.shape[0], dtype=torch.bool, device=device)
        )

        if agent_type.shape[0] != pred_traj.shape[0] or agent_batch.shape[0] != pred_traj.shape[0]:
            raise ValueError(
                "agent_type and agent_batch must have shape [n_agent] matching pred_traj. "
                f"got pred={tuple(pred_traj.shape)}, type={tuple(agent_type.shape)}, "
                f"batch={tuple(agent_batch.shape)}."
            )

        current_pos = (
            _as_float_tensor(current_pos, device=device) if current_pos is not None else None
        )
        gt_traj = _as_float_tensor(gt_traj, device=device) if gt_traj is not None else None
        gt_valid_mask = (
            _as_bool_tensor(gt_valid_mask, device=device)
            if gt_valid_mask is not None
            else None
        )
        agent_valid_mask = (
            _as_bool_tensor(agent_valid_mask, device=device)
            if agent_valid_mask is not None
            else torch.ones(pred_traj.shape[0], dtype=torch.bool, device=device)
        )

        pred_traj, gt_traj, gt_valid_mask = _trim_prediction_and_gt(
            pred_traj=pred_traj,
            gt_traj=gt_traj,
            gt_valid_mask=gt_valid_mask,
        )
        if pred_traj.shape[2] == 0:
            return

        if (
            self._fixed_type_scale is None
            and gt_traj is not None
            and gt_valid_mask is not None
            and current_pos is not None
        ):
            self._update_type_scale(
                gt_traj=gt_traj,
                gt_valid_mask=gt_valid_mask,
                current_pos=current_pos,
                agent_type=agent_type,
                agent_valid_mask=agent_valid_mask,
            )

        pair_sq_chunks = []
        pair_count_chunks = []
        gt_sq_chunks = []
        gt_count_chunks = []
        vcpd_pair_sq_chunks = []
        vcpd_known_chunks = []

        for scenario_index in _scenario_index_values(agent_batch):
            scenario_mask = (agent_batch == scenario_index) & agent_valid_mask
            if not bool(scenario_mask.any()):
                continue

            scenario_pred = pred_traj[scenario_mask]
            scenario_type = agent_type[scenario_mask]

            if gt_valid_mask is not None and bool(gt_valid_mask[scenario_mask].any()):
                pair_valid_mask = gt_valid_mask[scenario_mask]
            else:
                pair_valid_mask = torch.ones(
                    scenario_pred.shape[0],
                    scenario_pred.shape[2],
                    dtype=torch.bool,
                    device=device,
                )

            pair_sq_by_type, pair_count = _compute_pair_square_summaries(
                pred_traj=scenario_pred,
                valid_mask=pair_valid_mask,
                agent_type=scenario_type,
                num_agent_types=self.num_agent_types,
            )
            if pair_sq_by_type.shape[0] > 0:
                pair_sq_chunks.append(pair_sq_by_type.unsqueeze(0))
                pair_count_chunks.append(pair_count.unsqueeze(0))
                known = agent_rollout_valid_mask is not None and bool(
                    agent_validity_known[scenario_mask].all()
                )
                gated_squares = (
                    _compute_vehicle_gated_pair_squares(
                        pred_traj=scenario_pred,
                        valid_mask=pair_valid_mask,
                        agent_type=scenario_type,
                        agent_rollout_valid_mask=agent_rollout_valid_mask[scenario_mask],
                        num_agent_types=self.num_agent_types,
                    )
                    if known
                    else pair_sq_by_type
                )
                vcpd_pair_sq_chunks.append(gated_squares.unsqueeze(0))
                vcpd_known_chunks.append(known)

            if gt_traj is not None and gt_valid_mask is not None:
                scenario_gt_valid = gt_valid_mask[scenario_mask]
                if bool(scenario_gt_valid.any()):
                    gt_sq_by_type, gt_count = _compute_gt_square_summaries(
                        pred_traj=scenario_pred,
                        gt_traj=gt_traj[scenario_mask],
                        gt_valid_mask=scenario_gt_valid,
                        agent_type=scenario_type,
                        num_agent_types=self.num_agent_types,
                    )
                    gt_sq_chunks.append(gt_sq_by_type.unsqueeze(0))
                    gt_count_chunks.append(gt_count.unsqueeze(0))

        if pair_sq_chunks:
            self.pair_sq_by_type.append(torch.cat(pair_sq_chunks, dim=0))
            self.pair_count.append(torch.cat(pair_count_chunks, dim=0))
            self.vcpd_pair_sq_by_type.append(torch.cat(vcpd_pair_sq_chunks, dim=0))
            self.vcpd_known.append(
                torch.tensor(vcpd_known_chunks, dtype=torch.bool, device=device)
            )
        if gt_sq_chunks:
            self.gt_sq_by_type.append(torch.cat(gt_sq_chunks, dim=0))
            self.gt_count.append(torch.cat(gt_count_chunks, dim=0))

    def _update_type_scale(
        self,
        gt_traj: Tensor,
        gt_valid_mask: Tensor,
        current_pos: Tensor,
        agent_type: Tensor,
        agent_valid_mask: Tensor,
    ) -> None:
        """Accumulate per-agent-type displacement scale from validation GT.

        Args:
            gt_traj: GT future positions. Shape ``[n_agent, n_step, 2]``.
            gt_valid_mask: GT future valid mask. Shape ``[n_agent, n_step]``.
            current_pos: Simulation start positions. Shape ``[n_agent, 2]``.
            agent_type: Agent type. Shape ``[n_agent]``.
            agent_valid_mask: Valid mask at simulation start. Shape ``[n_agent]``.
        """
        valid_mask = gt_valid_mask & agent_valid_mask[:, None]
        if not bool(valid_mask.any()):
            return

        displacement = gt_traj - current_pos[:, None, :]
        square_distance = displacement.square().sum(dim=-1)
        for type_index in range(self.num_agent_types):
            type_valid = valid_mask & (agent_type[:, None] == type_index)
            if bool(type_valid.any()):
                self.scale_sq_sum[type_index] += square_distance[type_valid].sum(
                    dtype=torch.float64
                )
                self.scale_count[type_index] += type_valid.sum(dtype=torch.float64)

    def _compute_type_scale(self) -> Tensor:
        """Compute per-agent-type scale from accumulated GT displacements.

        Returns:
            Tensor: Scale per agent type. Shape ``[num_agent_types]``.
        """
        if self._fixed_type_scale is not None:
            return self._fixed_type_scale.to(
                device=self.scale_sq_sum.device,
                dtype=torch.float64,
            ).clamp_min(self.eps)

        scale = torch.ones_like(self.scale_sq_sum, dtype=torch.float64)
        valid_type = self.scale_count > 0
        if bool(valid_type.any()):
            scale[valid_type] = torch.sqrt(
                self.scale_sq_sum[valid_type] / self.scale_count[valid_type].clamp_min(self.eps)
            )
        return scale.clamp_min(self.eps)

    def _parse_fixed_type_scale(
        self,
        type_scale: Optional[Sequence[float]],
    ) -> Optional[Tensor]:
        """Validate the agent type scale given in the config and store it as a tensor."""
        if type_scale is None:
            return None
        values = [float(value) for value in type_scale]
        if len(values) != self.num_agent_types:
            raise ValueError(
                "type_scale length must match num_agent_types: "
                f"got {len(values)} values for {self.num_agent_types} types."
            )
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError(f"type_scale values must be finite positive numbers, got {values}.")
        return torch.tensor(values, dtype=torch.float64)

    def compute(self) -> Dict[str, Tensor]:
        """Compute the accumulated WOSAC-CPD and WOSAC-CES.

        Returns:
            Dict[str, Tensor]: Scalar metric dict to pass to Lightning/W&B.
        """
        device = self.scale_sq_sum.device
        pair_sq_by_type = _safe_cat_state(
            self.pair_sq_by_type,
            device=device,
            empty_shape=(0, 0, self.num_agent_types),
        )
        pair_count = _safe_cat_state(
            self.pair_count,
            device=device,
            empty_shape=(0, 0),
        )
        if pair_sq_by_type.numel() == 0 or pair_count.numel() == 0:
            return {}

        type_scale = self._compute_type_scale()
        inv_scale_square = type_scale.reciprocal().square()
        pair_distance = torch.sqrt(
            (pair_sq_by_type * inv_scale_square[None, None, :]).sum(dim=-1)
            / pair_count.clamp_min(self.eps)
        )
        pair_valid = pair_count > 0
        scenario_pair_valid = pair_valid.any(dim=1)
        if not bool(scenario_pair_valid.any()):
            return {}

        scenario_pair_sum = torch.where(
            pair_valid,
            pair_distance,
            torch.zeros_like(pair_distance),
        ).sum(dim=1)
        scenario_pair_count = pair_valid.sum(dim=1).to(dtype=torch.float64)
        scenario_cpd = scenario_pair_sum / scenario_pair_count.clamp_min(1.0)
        cpd = scenario_cpd[scenario_pair_valid].mean()

        metric_dict: Dict[str, Tensor] = {
            f"{self.prefix}/WOSAC-CPD/value": cpd.to(dtype=torch.float32),
        }
        vcpd_known = _safe_cat_state(
            self.vcpd_known, device=device, empty_shape=(0,)
        ).to(dtype=torch.bool)
        vcpd_scenario_valid = vcpd_known & scenario_pair_valid
        if bool(vcpd_scenario_valid.any()):
            gated_squares = _safe_cat_state(
                self.vcpd_pair_sq_by_type,
                device=device,
                empty_shape=(0, 0, self.num_agent_types),
            )
            gated_distance = torch.sqrt(
                (gated_squares * inv_scale_square[None, None, :]).sum(dim=-1)
                / pair_count.clamp_min(self.eps)
            )
            gated_scenario_mean = torch.where(
                pair_valid, gated_distance, torch.zeros_like(gated_distance)
            ).sum(dim=1) / scenario_pair_count.clamp_min(1.0)
            vcpd = gated_scenario_mean[vcpd_scenario_valid].mean()
            count = vcpd_scenario_valid.sum().to(dtype=torch.float32)
            metric_dict.update(
                {
                    f"{self.prefix}/WOSAC-V-CPD/value": vcpd.to(dtype=torch.float32),
                    f"{self.prefix}/WOSAC-V-CPD/CPD_reference": scenario_cpd[
                        vcpd_scenario_valid
                    ].mean().to(dtype=torch.float32),
                    f"{self.prefix}/WOSAC-V-CPD/scenario_count": count,
                    f"{self.prefix}/WOSAC-V-CPD/scenario_coverage": count
                    / scenario_pair_valid.sum().clamp_min(1).to(dtype=torch.float32),
                }
            )

        gt_sq_by_type = _safe_cat_state(
            self.gt_sq_by_type,
            device=device,
            empty_shape=(0, 0, self.num_agent_types),
        )
        gt_count = _safe_cat_state(
            self.gt_count,
            device=device,
            empty_shape=(0, 0),
        )
        if gt_sq_by_type.numel() > 0 and gt_count.numel() > 0:
            n_ces_scenario = min(int(gt_sq_by_type.shape[0]), int(pair_distance.shape[0]))
            if n_ces_scenario > 0:
                ces = self._compute_ces(
                    gt_sq_by_type=gt_sq_by_type[:n_ces_scenario],
                    gt_count=gt_count[:n_ces_scenario],
                    pair_distance=pair_distance[:n_ces_scenario],
                    pair_valid=pair_valid[:n_ces_scenario],
                    inv_scale_square=inv_scale_square,
                )
                if ces is not None:
                    metric_dict[f"{self.prefix}/WOSAC-CES/value"] = ces.to(dtype=torch.float32)

        return metric_dict

    def _compute_ces(
        self,
        gt_sq_by_type: Tensor,
        gt_count: Tensor,
        pair_distance: Tensor,
        pair_valid: Tensor,
        inv_scale_square: Tensor,
    ) -> Optional[Tensor]:
        """Compute WOSAC-CES over scenarios that have GT.

        Args:
            gt_sq_by_type: Per-type sum of squared distances between rollouts and GT.
                Shape ``[n_scenario, n_rollout, num_agent_types]``.
            gt_count: Valid count between rollouts and GT.
                Shape ``[n_scenario, n_rollout]``.
            pair_distance: Rollout pair distances. Shape ``[n_scenario, n_pair]``.
            pair_valid: Valid mask for rollout pair distances. Shape ``[n_scenario, n_pair]``.
            inv_scale_square: Inverse squared scale per agent type.
                Shape ``[num_agent_types]``.

        Returns:
            Optional[Tensor]: Mean CES, or ``None`` if it cannot be computed.
        """
        gt_distance = torch.sqrt(
            (gt_sq_by_type * inv_scale_square[None, None, :]).sum(dim=-1)
            / gt_count.clamp_min(self.eps)
        )
        gt_valid = gt_count > 0
        scenario_gt_valid = gt_valid.any(dim=1)
        scenario_pair_valid = pair_valid.any(dim=1)
        scenario_valid = scenario_gt_valid & scenario_pair_valid
        if not bool(scenario_valid.any()):
            return None

        gt_term = torch.where(gt_valid, gt_distance, torch.zeros_like(gt_distance)).sum(dim=1)
        gt_term = gt_term / gt_valid.sum(dim=1).to(dtype=torch.float64).clamp_min(1.0)

        n_rollout = int(gt_sq_by_type.shape[1])
        pair_sum = torch.where(
            pair_valid,
            pair_distance,
            torch.zeros_like(pair_distance),
        ).sum(dim=1)
        pair_term = pair_sum / float(max(n_rollout * n_rollout, 1))
        scenario_ces = gt_term - pair_term
        return scenario_ces[scenario_valid].mean()


def _get_agent_store(data: Any) -> Any:
    """Get the agent store from HeteroData.

    Args:
        data: PyG ``HeteroData`` batch.

    Returns:
        Any: The ``data["agent"]`` store.
    """
    return data["agent"]


def _get_agent_field(agent_store: Any, key: str) -> Tensor:
    """Read the required tensor from the agent store.

    Args:
        agent_store: PyG agent store.
        key: Name of the field to fetch.

    Returns:
        Tensor: The requested field tensor.
    """
    try:
        return agent_store[key]
    except (KeyError, TypeError):
        return getattr(agent_store, key)


def _get_optional_agent_batch(agent_store: Any, *, n_agent: int, device: torch.device) -> Tensor:
    """Get the agent batch tensor; fall back to a single scenario if missing.

    Args:
        agent_store: PyG agent store.
        n_agent: Number of agents.
        device: Device to place the result on.

    Returns:
        Tensor: Scenario index per agent. Shape ``[n_agent]``.
    """
    try:
        return _get_agent_field(agent_store, "batch")
    except AttributeError:
        return torch.zeros(n_agent, dtype=torch.long, device=device)


def update_wosac_distribution_metric_from_batch(
    metric: WOSACDistributionMetrics,
    data: Any,
    pred_traj: Tensor,
    num_historical_steps: int,
    include_gt: bool = True,
    agent_rollout_valid_mask: Optional[Tensor] = None,
    agent_validity_known: Optional[Tensor] = None,
) -> None:
    """Update the WOSAC distribution metric from a PyG batch and closed-loop rollouts.

    Args:
        metric: WOSAC distribution metric to update.
        data: Validation or test batch.
        pred_traj: Predicted closed-loop future positions.
            Shape ``[n_agent, n_rollout, n_step, 2]``.
        num_historical_steps: Number of history steps. WOMD default is 11.
        include_gt: If ``True``, compute CES and type scale from validation GT.
            If ``False``, compute CPD only, as in test.
    """
    agent_store = _get_agent_store(data)
    n_agent = int(pred_traj.shape[0])
    device = pred_traj.device

    position = _get_agent_field(agent_store, "position")
    valid_mask = _get_agent_field(agent_store, "valid_mask")
    agent_type = _get_agent_field(agent_store, "type")
    agent_batch = _get_optional_agent_batch(agent_store, n_agent=n_agent, device=device)

    current_index = max(0, int(num_historical_steps) - 1)
    future_start = int(num_historical_steps)
    n_step = int(pred_traj.shape[2])
    n_available_future = max(0, int(position.shape[1]) - future_start)
    n_gt_step = min(n_step, n_available_future)

    current_pos = position[:, current_index, :2]
    agent_valid_mask = valid_mask[:, current_index] if valid_mask.ndim == 2 else None
    if include_gt and n_gt_step > 0:
        gt_traj = position[:, future_start : future_start + n_gt_step, :2]
        gt_valid = valid_mask[:, future_start : future_start + n_gt_step]
    else:
        gt_traj = None
        gt_valid = None

    metric.update(
        pred_traj=pred_traj,
        agent_type=agent_type,
        agent_batch=agent_batch,
        current_pos=current_pos,
        gt_traj=gt_traj,
        gt_valid_mask=gt_valid,
        agent_valid_mask=agent_valid_mask,
        agent_rollout_valid_mask=agent_rollout_valid_mask,
        agent_validity_known=agent_validity_known,
    )


def _trainer_is_testing(model: Any) -> bool:
    """Check whether the current Lightning loop is a test loop.

    Args:
        model: LightningModule instance.

    Returns:
        bool: ``True`` if in the test loop.
    """
    trainer = getattr(model, "trainer", None)
    state = getattr(trainer, "state", None)
    state_fn = str(getattr(state, "fn", "")).lower()
    if "test" in state_fn:
        return True
    return bool(getattr(trainer, "testing", False))


def _prediction_update_key(
    metric: WOSACDistributionMetrics,
    data: Any,
    pred_traj: Tensor,
) -> tuple[int, int, int]:
    """Build a key to avoid accumulating the same rollout twice.

    Args:
        metric: Metric being updated.
        data: Validation or test batch object.
        pred_traj: Closed-loop rollout position tensor.
            Shape ``[n_agent, n_rollout, n_step, 2]``.

    Returns:
        tuple[int, int, int]: Identifiers of the metric, batch, and prediction tensor.
    """
    data_ptr = int(pred_traj.data_ptr()) if pred_traj.numel() > 0 else 0
    return (id(metric), id(data), data_ptr)


def update_wosac_distribution_metric_from_model(
    model: Any,
    data: Any,
    pred_traj: Tensor,
    agent_rollout_valid_mask: Optional[Tensor] = None,
    agent_validity_known: Optional[Tensor] = None,
) -> None:
    """Pick the metric matching the current Lightning loop and update it.

    Args:
        model: LightningModule instance such as ``SMARTFlow``.
        data: Validation or test batch.
        pred_traj: Predicted closed-loop future positions.
            Shape ``[n_agent, n_rollout, n_step, 2]``.
    """
    if pred_traj.ndim != 4 or int(pred_traj.shape[-1]) != 2:
        return

    is_testing = _trainer_is_testing(model)
    metric_name = (
        "test_wosac_distribution_metrics"
        if is_testing
        else "wosac_distribution_metrics"
    )
    metric = getattr(model, metric_name, None)
    if metric is None:
        return

    update_key = _prediction_update_key(metric, data, pred_traj)
    if getattr(model, "_last_wosac_distribution_update_key", None) == update_key:
        return
    setattr(model, "_last_wosac_distribution_update_key", update_key)

    update_wosac_distribution_metric_from_batch(
        metric=metric,
        data=data,
        pred_traj=pred_traj,
        num_historical_steps=int(getattr(model, "num_historical_steps")),
        include_gt=not is_testing,
        agent_rollout_valid_mask=agent_rollout_valid_mask,
        agent_validity_known=agent_validity_known,
    )


def log_and_reset_wosac_distribution_metric(
    model: Any,
    metric: WOSACDistributionMetrics,
) -> None:
    """Log the accumulated WOSAC distribution metric and reset its state.

    Args:
        model: LightningModule instance.
        metric: Metric to compute and reset.
    """
    metric_dict = metric.compute()
    if metric_dict:
        model.log_dict(
            metric_dict,
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=False,
        )
    metric.reset()
