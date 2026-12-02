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
"""Accumulate WOSAC 2025 scores across a validation epoch.

This module keeps no metric mathematics of its own. Every number comes from
``src.metrics.wosac_scorer``, the independently written GPU evaluator; this file
only reads the ground-truth scenario for a rollout, reshapes predictions into
the evaluator's input, sums the per-scenario results, and divides by the number
of scenarios at the end of the epoch. The field names are read from the Waymo
protobuf descriptors rather than listed here, so a new metric field appears
without a code change.
"""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Dict, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import tensorflow as tf
import torch
import torchmetrics
from google.protobuf import text_format
from google.protobuf.descriptor import Descriptor, FieldDescriptor
from torch import Tensor
from waymo_open_dataset.protos import scenario_pb2
from waymo_open_dataset.protos import sim_agents_metrics_pb2
from waymo_open_dataset.protos import sim_agents_submission_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs

from src.metrics import wosac_scorer

_SIM_AGENTS_2025_NAMESPACE = "sim_agents_2025"
_SIM_AGENTS_2025_VERSION = "2025"
_SIM_AGENTS_2025_CHALLENGE_TYPE = getattr(
    getattr(submission_specs, "ChallengeType", None),
    "SIM_AGENTS",
    None,
)
_FAST_WOSAC_CONFIG_PATH = (
    Path(__file__).resolve().parent / "challenge_2025_sim_agents_config.textproto"
)
_NUMERIC_FIELD_TYPES = {
    FieldDescriptor.TYPE_DOUBLE,
    FieldDescriptor.TYPE_FLOAT,
    FieldDescriptor.TYPE_INT32,
    FieldDescriptor.TYPE_INT64,
    FieldDescriptor.TYPE_UINT32,
    FieldDescriptor.TYPE_UINT64,
    FieldDescriptor.TYPE_SINT32,
    FieldDescriptor.TYPE_SINT64,
    FieldDescriptor.TYPE_FIXED32,
    FieldDescriptor.TYPE_FIXED64,
    FieldDescriptor.TYPE_SFIXED32,
    FieldDescriptor.TYPE_SFIXED64,
    FieldDescriptor.TYPE_BOOL,
}
_REQUIRED_2025_SCENARIO_FIELDS = {
    "traffic_light_violation_likelihood",
    "simulated_traffic_light_violation_rate",
}
_REQUIRED_2025_BUCKET_FIELDS = {
    "simulated_traffic_light_violation_rate",
}
_SCORED_SCENARIO_COUNT_STATE = "scored_scenario_count"
_TF_RUNTIME_CONFIGURED = False
_GT_SCENARIO_CACHE: Dict[str, dict] = {}


def _clear_sim_agents_caches() -> None:
    _GT_SCENARIO_CACHE.clear()


def _read_nonnegative_int_env(var_name: str, default: int) -> int:
    raw_value = os.environ.get(var_name, "").strip()
    if not raw_value:
        return default
    try:
        return max(0, int(raw_value))
    except ValueError as exc:
        raise RuntimeError(
            f"{var_name} must be an integer, got {raw_value!r}."
        ) from exc


def _configure_tensorflow_runtime() -> None:
    """Keep TensorFlow as a lightweight TFRecord reader beside the torch metric."""
    global _TF_RUNTIME_CONFIGURED
    if _TF_RUNTIME_CONFIGURED:
        return

    intra_op_threads = max(
        1, _read_nonnegative_int_env("FLOW_ERD_WOSAC_TF_INTRA_OP_THREADS", 1)
    )
    inter_op_threads = max(
        1, _read_nonnegative_int_env("FLOW_ERD_WOSAC_TF_INTER_OP_THREADS", 1)
    )

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass

    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra_op_threads)
    except RuntimeError:
        pass

    try:
        tf.config.threading.set_inter_op_parallelism_threads(inter_op_threads)
    except RuntimeError:
        pass

    _TF_RUNTIME_CONFIGURED = True


def _read_single_record_tfrecord(record_path: str) -> bytes:
    dataset = tf.data.TFRecordDataset(record_path, compression_type="")
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    dataset = dataset.with_options(options)
    for data in dataset.take(1):
        return bytes(data.numpy())
    raise RuntimeError(f"TFRecord file is empty: {record_path}")


def _get_waymo_version_string() -> str:
    try:
        return version("waymo-open-dataset-tf-2-12-0")
    except PackageNotFoundError:
        return "unknown"


def _get_scalar_field_names(
    message_descriptor: Descriptor,
    skip_names: Sequence[str] = (),
) -> Tuple[str, ...]:
    scalar_field_names = []
    for field in message_descriptor.fields:
        if field.name in skip_names:
            continue
        if field.label == FieldDescriptor.LABEL_REPEATED:
            continue
        if field.type not in _NUMERIC_FIELD_TYPES:
            continue
        scalar_field_names.append(field.name)
    return tuple(scalar_field_names)


def _validate_waymo_sim_agents_2025_runtime_support() -> None:
    scenario_field_names = set(
        _get_scalar_field_names(
            sim_agents_metrics_pb2.SimAgentMetrics.DESCRIPTOR,
            skip_names=("scenario_id",),
        )
    )
    bucket_field_names = set(
        _get_scalar_field_names(
            sim_agents_metrics_pb2.SimAgentsBucketedMetrics.DESCRIPTOR,
        )
    )
    missing_scenario_fields = sorted(
        _REQUIRED_2025_SCENARIO_FIELDS - scenario_field_names
    )
    missing_bucket_fields = sorted(_REQUIRED_2025_BUCKET_FIELDS - bucket_field_names)
    if missing_scenario_fields or missing_bucket_fields:
        raise RuntimeError(
            "The installed waymo-open-dataset package is missing 2025 Sim Agents fields. "
            f"Current version={_get_waymo_version_string()}. "
            f"scenario missing={missing_scenario_fields}, "
            f"bucket missing={missing_bucket_fields}."
        )


def _load_waymo_sim_agents_2025_config() -> (
    sim_agents_metrics_pb2.SimAgentMetricsConfig
):
    if _SIM_AGENTS_2025_CHALLENGE_TYPE is None:
        raise RuntimeError(
            "The installed waymo-open-dataset package does not provide the 2025 Sim Agents challenge type. "
            f"Current version={_get_waymo_version_string()}. "
            "WOSAC 2024 evaluation is not allowed; per the README, "
            "waymo-open-dataset-tf-2-12-0==1.6.7 or later is required."
        )
    if not _FAST_WOSAC_CONFIG_PATH.exists():
        raise RuntimeError(
            f"Fast WOSAC 2025 config file not found: {_FAST_WOSAC_CONFIG_PATH}"
        )

    config = sim_agents_metrics_pb2.SimAgentMetricsConfig()
    with _FAST_WOSAC_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        text_format.Parse(handle.read(), config)

    traffic_light_weight = float(config.traffic_light_violation.metametric_weight)
    if traffic_light_weight <= 0.0:
        raise RuntimeError(
            "Read the Fast WOSAC config, but the traffic_light_violation weight is 0. "
            "This environment is not a 2025 Sim Agents evaluation environment."
        )
    return config


def _load_scenario_proto(scenario_file: str) -> scenario_pb2.Scenario:
    _configure_tensorflow_runtime()
    scenario = scenario_pb2.Scenario()
    scenario.ParseFromString(_read_single_record_tfrecord(scenario_file))
    return scenario


def _clone_to_device(value, device: torch.device):
    if isinstance(value, Tensor):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _clone_to_device(child, device) for key, child in value.items()}
    if isinstance(value, list):
        return [_clone_to_device(child, device) for child in value]
    if isinstance(value, tuple):
        return tuple(_clone_to_device(child, device) for child in value)
    return value


def _load_gt_scenario_for_device(
    scenario_file: str,
    device: torch.device,
) -> dict:
    gt_scenario = _GT_SCENARIO_CACHE.get(scenario_file)
    if gt_scenario is None:
        gt_scenario = wosac_scorer.extract_gt_scenario(
            _load_scenario_proto(scenario_file),
            device="cpu",
        )
        _GT_SCENARIO_CACHE[scenario_file] = gt_scenario
    return _clone_to_device(gt_scenario, device)


def _resolve_metric_device(device=None, *values) -> torch.device:
    if device is not None:
        return torch.device(device)
    for value in values:
        if isinstance(value, Tensor):
            return value.device
    return torch.device("cpu")


def _as_tensor(
    value, *, device: torch.device, dtype: torch.dtype | None = None
) -> Tensor:
    if isinstance(value, Tensor):
        out = value.detach()
    else:
        out = torch.as_tensor(value)
    if dtype is None:
        return out.to(device=device)
    return out.to(device=device, dtype=dtype)


def _prediction_arrays_to_fast_bundle(
    agent_id,
    pred_traj,
    pred_z,
    pred_head,
    device: torch.device,
) -> dict:
    agent_id_tensor = _as_tensor(agent_id, device=device, dtype=torch.int32)
    pred_traj_tensor = _as_tensor(pred_traj, device=device, dtype=torch.float32)
    pred_z_tensor = _as_tensor(pred_z, device=device, dtype=torch.float32)
    pred_head_tensor = _as_tensor(pred_head, device=device, dtype=torch.float32)

    if pred_traj_tensor.ndim != 4 or pred_traj_tensor.shape[-1] != 2:
        raise ValueError(
            "pred_traj must have shape [n_agent, n_rollout, n_step, 2], "
            f"got {tuple(pred_traj_tensor.shape)}."
        )
    if pred_z_tensor.shape != pred_traj_tensor.shape[:-1]:
        raise ValueError(
            "pred_z must have shape [n_agent, n_rollout, n_step], "
            f"got {tuple(pred_z_tensor.shape)} for pred_traj={tuple(pred_traj_tensor.shape)}."
        )
    if pred_head_tensor.shape != pred_traj_tensor.shape[:-1]:
        raise ValueError(
            "pred_head must have shape [n_agent, n_rollout, n_step], "
            f"got {tuple(pred_head_tensor.shape)} for pred_traj={tuple(pred_traj_tensor.shape)}."
        )

    simulated_states = (
        torch.cat(
            [
                pred_traj_tensor,
                pred_z_tensor.unsqueeze(-1),
                pred_head_tensor.unsqueeze(-1),
            ],
            dim=-1,
        )
        .permute(1, 0, 2, 3)
        .contiguous()
    )
    return {
        "agent_id": agent_id_tensor,
        "simulated_states": simulated_states,
    }


def _scenario_rollout_proto_to_fast_bundle(
    scenario_rollout: sim_agents_submission_pb2.ScenarioRollouts,
    device: torch.device,
) -> dict:
    if len(scenario_rollout.joint_scenes) == 0:
        raise ValueError("ScenarioRollouts must contain at least one JointScene.")

    first_scene = scenario_rollout.joint_scenes[0]
    agent_ids = [int(traj.object_id) for traj in first_scene.simulated_trajectories]
    if len(agent_ids) == 0:
        raise ValueError(
            "ScenarioRollouts JointScene must contain simulated trajectories."
        )

    n_rollout = len(scenario_rollout.joint_scenes)
    n_agent = len(agent_ids)
    n_step = len(first_scene.simulated_trajectories[0].center_x)
    simulated_states = torch.empty(
        (n_rollout, n_agent, n_step, 4),
        dtype=torch.float32,
        device=device,
    )
    for rollout_idx, joint_scene in enumerate(scenario_rollout.joint_scenes):
        scene_agent_ids = [
            int(traj.object_id) for traj in joint_scene.simulated_trajectories
        ]
        if scene_agent_ids != agent_ids:
            raise ValueError("All JointScene objects must share the same agent order.")
        for agent_idx, trajectory in enumerate(joint_scene.simulated_trajectories):
            if len(trajectory.center_x) != n_step:
                raise ValueError(
                    "All simulated trajectories must share the same step count."
                )
            simulated_states[rollout_idx, agent_idx, :, 0] = torch.as_tensor(
                trajectory.center_x,
                dtype=torch.float32,
                device=device,
            )
            simulated_states[rollout_idx, agent_idx, :, 1] = torch.as_tensor(
                trajectory.center_y,
                dtype=torch.float32,
                device=device,
            )
            simulated_states[rollout_idx, agent_idx, :, 2] = torch.as_tensor(
                trajectory.center_z,
                dtype=torch.float32,
                device=device,
            )
            simulated_states[rollout_idx, agent_idx, :, 3] = torch.as_tensor(
                trajectory.heading,
                dtype=torch.float32,
                device=device,
            )

    return {
        "agent_id": torch.tensor(agent_ids, dtype=torch.int32, device=device),
        "simulated_states": simulated_states,
    }


def _fast_result_to_proto(
    scenario_id: str,
    fast_result,
) -> sim_agents_metrics_pb2.SimAgentMetrics:
    if isinstance(fast_result, sim_agents_metrics_pb2.SimAgentMetrics):
        return fast_result

    scenario_metrics = sim_agents_metrics_pb2.SimAgentMetrics(
        scenario_id=str(scenario_id)
    )
    for field_name, value in dict(fast_result).items():
        if field_name == "scenario_id":
            scenario_metrics.scenario_id = str(value)
            continue
        if hasattr(scenario_metrics, field_name):
            setattr(scenario_metrics, field_name, float(value))
    return scenario_metrics


def _compute_scenario_metrics_from_fast_bundle(
    config: sim_agents_metrics_pb2.SimAgentMetricsConfig,
    scenario_file: str,
    scenario_rollouts: dict,
    device: torch.device,
) -> sim_agents_metrics_pb2.SimAgentMetrics:
    gt_scenario = _load_gt_scenario_for_device(
        scenario_file=scenario_file,
        device=device,
    )
    fast_result = wosac_scorer.compute_scenario_metrics_for_bundle(
        config=config,
        gt_scenario=gt_scenario,
        scenario_rollouts=scenario_rollouts,
        version=_SIM_AGENTS_2025_VERSION,
    )
    return _fast_result_to_proto(str(gt_scenario["scenario_id"]), fast_result)


def _compute_scenario_metrics_from_arrays(
    config: sim_agents_metrics_pb2.SimAgentMetricsConfig,
    scenario_file: str,
    agent_id,
    pred_traj,
    pred_z,
    pred_head,
    device=None,
) -> sim_agents_metrics_pb2.SimAgentMetrics:
    metric_device = _resolve_metric_device(device, pred_traj, pred_z, pred_head)
    return _compute_scenario_metrics_from_fast_bundle(
        config=config,
        scenario_file=scenario_file,
        scenario_rollouts=_prediction_arrays_to_fast_bundle(
            agent_id=agent_id,
            pred_traj=pred_traj,
            pred_z=pred_z,
            pred_head=pred_head,
            device=metric_device,
        ),
        device=metric_device,
    )


def _compute_scenario_metrics(
    config: sim_agents_metrics_pb2.SimAgentMetricsConfig,
    scenario_file: str,
    scenario_rollout: sim_agents_submission_pb2.ScenarioRollouts,
    device=None,
) -> sim_agents_metrics_pb2.SimAgentMetrics:
    metric_device = _resolve_metric_device(device)
    return _compute_scenario_metrics_from_fast_bundle(
        config=config,
        scenario_file=scenario_file,
        scenario_rollouts=_scenario_rollout_proto_to_fast_bundle(
            scenario_rollout,
            device=metric_device,
        ),
        device=metric_device,
    )


class SimAgentsMetrics(torchmetrics.Metric):
    """Sum WOSAC 2025 scenario scores and report their epoch mean.

    One running sum is registered per numeric field of Waymo's
    ``SimAgentMetrics`` message, plus a count of scored scenarios. Summing keeps
    the multi-device path trivial: every rank contributes its own partial sums,
    the sums are added, and the division happens once at the end.
    """

    def __init__(self, metric_prefix: str) -> None:
        super().__init__()
        self.metric_prefix = metric_prefix
        self.metric_namespace = f"{metric_prefix}/{_SIM_AGENTS_2025_NAMESPACE}"
        self.metric_mean_namespace = (
            f"{metric_prefix}/{_SIM_AGENTS_2025_NAMESPACE}_mean"
        )

        _configure_tensorflow_runtime()
        _validate_waymo_sim_agents_2025_runtime_support()
        self.sim_agents_config = _load_waymo_sim_agents_2025_config()
        self.scenario_metric_field_names = _get_scalar_field_names(
            sim_agents_metrics_pb2.SimAgentMetrics.DESCRIPTOR,
            skip_names=("scenario_id",),
        )
        self.bucket_metric_field_names = _get_scalar_field_names(
            sim_agents_metrics_pb2.SimAgentsBucketedMetrics.DESCRIPTOR,
        )
        for field_name in self.scenario_metric_field_names:
            self._register_running_sum(field_name)
        self._register_running_sum(_SCORED_SCENARIO_COUNT_STATE)

    def _register_running_sum(self, state_name: str) -> None:
        self.add_state(
            state_name,
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )

    @property
    def _scored_scenario_count(self) -> Tensor:
        return getattr(self, _SCORED_SCENARIO_COUNT_STATE)

    def reset(self) -> None:
        super().reset()
        _clear_sim_agents_caches()

    def _update_metric_states(
        self,
        scenario_metrics: sim_agents_metrics_pb2.SimAgentMetrics,
    ) -> None:
        self._scored_scenario_count.add_(1.0)
        for field_name in self.scenario_metric_field_names:
            getattr(self, field_name).add_(float(getattr(scenario_metrics, field_name)))

    def get_state_tensor(self, device: torch.device) -> Tensor:
        state_values = [self._scored_scenario_count.detach().to(device=device)]
        state_values.extend(
            getattr(self, field_name).detach().to(device=device)
            for field_name in self.scenario_metric_field_names
        )
        return torch.stack(state_values)

    def compute_from_state_tensor(self, state_tensor: Tensor) -> Dict[str, Tensor]:
        scenario_counter = state_tensor[0]
        if scenario_counter.item() == 0:
            zero_value = scenario_counter * 0.0
            out_dict: Dict[str, Tensor] = {
                f"{self.metric_namespace}/scenario_counter": zero_value.clone(),
            }
            for field_name in self.bucket_metric_field_names:
                out_dict[f"{self.metric_namespace}/{field_name}"] = zero_value.clone()
            for field_name in self.scenario_metric_field_names:
                out_dict[f"{self.metric_mean_namespace}/{field_name}"] = (
                    zero_value.clone()
                )
            return out_dict

        mean_metric_tensors = {
            field_name: state_tensor[field_idx + 1] / scenario_counter
            for field_idx, field_name in enumerate(self.scenario_metric_field_names)
        }
        mean_metric_scalars = {
            field_name: float(metric_value.item())
            for field_name, metric_value in mean_metric_tensors.items()
        }
        mean_metrics = sim_agents_metrics_pb2.SimAgentMetrics(
            scenario_id="",
            **mean_metric_scalars,
        )
        bucket_metrics = wosac_scorer.aggregate_metrics_to_buckets(
            self.sim_agents_config,
            mean_metrics,
        )

        out_dict: Dict[str, Tensor] = {
            f"{self.metric_namespace}/scenario_counter": scenario_counter.clone(),
        }
        for field_name in self.bucket_metric_field_names:
            out_dict[f"{self.metric_namespace}/{field_name}"] = (
                scenario_counter.new_tensor(float(getattr(bucket_metrics, field_name)))
            )
        for field_name, metric_value in mean_metric_tensors.items():
            out_dict[f"{self.metric_mean_namespace}/{field_name}"] = metric_value
        return out_dict

    def update(self, *args, **kwargs) -> None:
        """Forward to the rollout entry point.

        torchmetrics declares ``update`` abstract, so the class must define it.
        Both real entry points are named after what they accept, and this only
        forwards to the one that takes Waymo submission messages.
        """
        self.update_from_scenario_rollouts(*args, **kwargs)

    def update_from_scenario_rollouts(
        self,
        ground_truth_files: Sequence[str],
        rollout_messages: Sequence[sim_agents_submission_pb2.ScenarioRollouts],
    ) -> None:
        """Score rollouts that already exist as Waymo submission messages."""
        if not rollout_messages:
            return

        self._computed = None
        self._update_count += 1

        try:
            for scenario_file, scenario_rollout in zip(
                ground_truth_files, rollout_messages
            ):
                self._update_metric_states(
                    _compute_scenario_metrics(
                        config=self.sim_agents_config,
                        scenario_file=scenario_file,
                        scenario_rollout=scenario_rollout,
                    )
                )
        finally:
            _clear_sim_agents_caches()

    def update_from_prediction_tensors(
        self,
        ground_truth_files: Sequence[str],
        agent_ids: Tensor,
        scenario_of_agent: Tensor,
        rollout_xy: Tensor,
        rollout_z: Tensor,
        rollout_heading: Tensor,
        return_vehicle_validity: bool = False,
    ) -> dict[str, Tensor] | None:
        """Score rollouts held as one concatenated tensor per batch.

        Agents of every scenario in the batch arrive stacked together, so the
        rows are split back per scenario using the scenario index each agent
        carries, and each slice is scored on its own ground-truth scenario.

        When requested, return ``agent_rollout_valid_mask`` with shape
        ``[n_agent, n_rollout]`` and ``agent_validity_known`` with shape
        ``[n_agent]`` in the input row order. Unknown or current-invalid GT
        IDs are not marked valid. The scalar WOSAC state is unchanged.
        """
        scenario_count = len(ground_truth_files)
        validity_output = None
        if return_vehicle_validity:
            validity_output = {
                "agent_rollout_valid_mask": torch.zeros(
                    (int(agent_ids.shape[0]), int(rollout_xy.shape[1])),
                    dtype=torch.bool,
                    device=rollout_xy.device,
                ),
                "agent_validity_known": torch.zeros(
                    int(agent_ids.shape[0]), dtype=torch.bool, device=rollout_xy.device
                ),
            }
        if scenario_count == 0:
            return validity_output

        self._computed = None
        self._update_count += 1

        agent_counts = torch.bincount(
            scenario_of_agent.detach().to(device="cpu", dtype=torch.long),
            minlength=scenario_count,
        ).tolist()
        metric_device = rollout_xy.device

        first_row = 0
        try:
            for scenario_index, (scenario_file, agent_count) in enumerate(
                zip(ground_truth_files, agent_counts)
            ):
                last_row = first_row + int(agent_count)
                rows = slice(first_row, last_row)
                if return_vehicle_validity:
                    rows = torch.nonzero(
                        scenario_of_agent == scenario_index, as_tuple=False
                    ).flatten()
                    gt_scenario = _load_gt_scenario_for_device(
                        scenario_file=scenario_file, device=metric_device
                    )
                    bundle = _prediction_arrays_to_fast_bundle(
                        agent_id=agent_ids[rows],
                        pred_traj=rollout_xy[rows],
                        pred_z=rollout_z[rows],
                        pred_head=rollout_heading[rows],
                        device=metric_device,
                    )
                    fast_result = wosac_scorer.compute_scenario_metrics_for_bundle(
                        config=self.sim_agents_config,
                        gt_scenario=gt_scenario,
                        scenario_rollouts=bundle,
                        version=_SIM_AGENTS_2025_VERSION,
                    )
                    self._update_metric_states(
                        _fast_result_to_proto(
                            str(gt_scenario["scenario_id"]), fast_result
                        )
                    )
                    vehicle_validity = wosac_scorer.compute_vehicle_rollout_validity(
                        gt_scenario=gt_scenario, scenario_rollouts=bundle
                    )
                    gt_id_lookup = {
                        int(value): index
                        for index, value in enumerate(
                            vehicle_validity["object_id"].tolist()
                        )
                    }
                    for input_row in rows.tolist():
                        gt_row = gt_id_lookup.get(int(agent_ids[input_row]))
                        if gt_row is not None:
                            validity_output["agent_rollout_valid_mask"][input_row] = (
                                vehicle_validity["valid_rollouts"][:, gt_row]
                            )
                            validity_output["agent_validity_known"][input_row] = (
                                vehicle_validity["validity_known"][gt_row]
                            )
                else:
                    self._update_metric_states(
                        _compute_scenario_metrics_from_arrays(
                            config=self.sim_agents_config,
                            scenario_file=scenario_file,
                            agent_id=agent_ids[rows],
                            pred_traj=rollout_xy[rows],
                            pred_z=rollout_z[rows],
                            pred_head=rollout_heading[rows],
                            device=metric_device,
                        )
                    )
                first_row = last_row
        finally:
            _clear_sim_agents_caches()
        return validity_output

    def compute(self) -> Dict[str, Tensor]:
        return self.compute_from_state_tensor(
            self.get_state_tensor(device=self._scored_scenario_count.device)
        )
