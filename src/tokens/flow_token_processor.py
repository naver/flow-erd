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

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from src.data.cache_schema import CONTINUOUS_AGENT_CACHE_VERSION
from src.controls.kinematics import (
    CONTROL_FLOW_DIM,
    DEFAULT_CONTROL_CYCLIST_NO_SLIP_POINT_RATIO,
    DEFAULT_CONTROL_POS_SCALE_M,
    DEFAULT_CONTROL_ROUND_TRIP_MAX_POSITION_ERROR_M,
    DEFAULT_CONTROL_VEHICLE_NO_SLIP_POINT_RATIO,
    DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD,
    POSE_FLOW_DIM,
    build_rolling_control_target,
    build_rolling_control_target_with_round_trip_error,
    validate_control_no_slip_ratio_config,
    validate_control_yaw_scale_config,
)
from src.tokens.token_processor import TokenProcessor
from src.common.flow_horizon import validate_flow_window_steps
from src.common.rollout import transform_to_local
from src.data.continuous_agent_cache import (
    FLOW_CONTEXT_TOKEN_COUNT,
    cached_context_features,
)


FLOW_TRAIN_ANCHOR_COUNT = 16
FLOW_TARGET_SIDECAR_ROW_ORDER_ANCHOR_MAJOR = "anchor_major_v1"
FLOW_TARGET_SIDECAR_DIRNAME = "flow_target_sidecars"

# What the processor hands to the model for one batch: the tokenized-map dict
# and the continuous agent-state dict, in that order.
ProcessedBatch = Tuple[Dict[str, Tensor], Dict[str, Tensor]]


class FlowTokenProcessor(TokenProcessor):
    """Builds anchor targets for flow training and metadata for evaluation."""

    def __init__(
        self,
        map_token_file: str,
        flow_window_steps: int = 20,
        use_prefix_valid_future_loss_mask: bool = False,
        control_pos_scale_m: float = DEFAULT_CONTROL_POS_SCALE_M,
        control_vehicle_yaw_scale_rad: float = DEFAULT_CONTROL_VEHICLE_YAW_SCALE_RAD,
        control_pedestrian_yaw_scale_rad: float = 0.20,
        control_cyclist_yaw_scale_rad: float = 0.06,
        control_vehicle_no_slip_point_ratio: float = DEFAULT_CONTROL_VEHICLE_NO_SLIP_POINT_RATIO,
        control_cyclist_no_slip_point_ratio: float = DEFAULT_CONTROL_CYCLIST_NO_SLIP_POINT_RATIO,
        control_round_trip_max_position_error_m: float = DEFAULT_CONTROL_ROUND_TRIP_MAX_POSITION_ERROR_M,
    ) -> None:
        super().__init__(map_token_file=map_token_file)
        self.flow_window_steps = validate_flow_window_steps(
            flow_window_steps=flow_window_steps,
            commit_steps=self.shift,
        )
        self.use_prefix_valid_future_loss_mask = bool(use_prefix_valid_future_loss_mask)
        self.control_pos_scale_m = float(control_pos_scale_m)
        self.control_vehicle_yaw_scale_rad = control_vehicle_yaw_scale_rad
        self.control_pedestrian_yaw_scale_rad = control_pedestrian_yaw_scale_rad
        self.control_cyclist_yaw_scale_rad = control_cyclist_yaw_scale_rad
        (
            self.control_vehicle_no_slip_point_ratio,
            self.control_cyclist_no_slip_point_ratio,
        ) = validate_control_no_slip_ratio_config(
            vehicle_no_slip_point_ratio=control_vehicle_no_slip_point_ratio,
            cyclist_no_slip_point_ratio=control_cyclist_no_slip_point_ratio,
        )
        (
            self.control_vehicle_yaw_scale_rad,
            self.control_pedestrian_yaw_scale_rad,
            self.control_cyclist_yaw_scale_rad,
        ) = validate_control_yaw_scale_config(
            vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
            pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
            cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
        )
        self.control_round_trip_max_position_error_m = float(
            control_round_trip_max_position_error_m
        )
        if self.control_round_trip_max_position_error_m <= 0.0:
            raise ValueError(
                "control_round_trip_max_position_error_m must be positive, "
                f"got {self.control_round_trip_max_position_error_m}."
            )
        self.flow_target_dim = CONTROL_FLOW_DIM
        self._flow_target_sidecar_fingerprint = self._build_flow_target_sidecar_fingerprint()
        self._configured_flow_target_sidecar_root: Path | None = None

    def forward(self, data: HeteroData) -> ProcessedBatch:
        """Build map tokens and continuous agent-state features with flow targets.

        Args:
            data: Raw scene batch.

        Returns:
            ProcessedBatch:
                Map-token dict and continuous agent-state dict.
        """
        if self.training:
            return self._load_training_sidecar_batch(data)
        return self._compute_online(data)

    def _compute_online(self, data: HeteroData) -> ProcessedBatch:
        tokenized_map = self.tokenize_map(data)
        agent_features, processed_agent = self.build_agent_features(
            data,
            return_preprocessed=True,
        )
        agent_features = self._build_flow_targets(
            data=data,
            agent_features=agent_features,
            processed_agent=processed_agent,
        )
        return tokenized_map, agent_features

    def _file_sha1(self, path: str) -> str:
        digest = hashlib.sha1()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _build_flow_target_sidecar_fingerprint(self) -> str:
        payload = {
            "version": 6,
            "continuous_agent_cache_version": CONTINUOUS_AGENT_CACHE_VERSION,
            "map_token_sha1": self._file_sha1(self.map_token_file_path),
            "shift": int(self.shift),
            "flow_window_steps": int(self.flow_window_steps),
            "flow_train_anchor_count": int(FLOW_TRAIN_ANCHOR_COUNT),
            "flow_context_token_count": int(FLOW_CONTEXT_TOKEN_COUNT),
            "flow_context_history": "fine_10hz_pair_valid_v1",
            "use_prefix_valid_future_loss_mask": bool(self.use_prefix_valid_future_loss_mask),
            "control_pos_scale_m": float(self.control_pos_scale_m),
            "control_vehicle_yaw_scale_rad": (
                None
                if self.control_vehicle_yaw_scale_rad is None
                else float(self.control_vehicle_yaw_scale_rad)
            ),
            "control_pedestrian_yaw_scale_rad": (
                None
                if self.control_pedestrian_yaw_scale_rad is None
                else float(self.control_pedestrian_yaw_scale_rad)
            ),
            "control_cyclist_yaw_scale_rad": (
                None
                if self.control_cyclist_yaw_scale_rad is None
                else float(self.control_cyclist_yaw_scale_rad)
            ),
            "control_vehicle_no_slip_point_ratio": float(self.control_vehicle_no_slip_point_ratio),
            "control_cyclist_no_slip_point_ratio": float(self.control_cyclist_no_slip_point_ratio),
            "control_round_trip_max_position_error_m": float(
                self.control_round_trip_max_position_error_m
            ),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha1(encoded).hexdigest()[:16]

    def flow_target_sidecar_root(self, cache_root: str | Path) -> Path:
        """Return the canonical fingerprinted sidecar directory for one cache."""

        return (
            Path(cache_root)
            / FLOW_TARGET_SIDECAR_DIRNAME
            / self._flow_target_sidecar_fingerprint
        )

    def configure_flow_target_sidecar(self, cache_root: str | Path) -> Path:
        """Bind training-side sidecar IO to the canonical cache-relative directory."""

        root = self.flow_target_sidecar_root(cache_root)
        self._configured_flow_target_sidecar_root = root
        return root

    def _flow_target_sidecar_root(self) -> Path:
        if self._configured_flow_target_sidecar_root is None:
            raise RuntimeError(
                "Flow target sidecars are mandatory during training but were not "
                "configured from paths.cache_root."
            )
        return self._configured_flow_target_sidecar_root

    def _scenario_ids_from_data(self, data: HeteroData) -> List[str]:
        scenario_ids = getattr(data, "scenario_id", None)
        if scenario_ids is None and isinstance(data, dict):
            scenario_ids = data.get("scenario_id")
        if scenario_ids is None:
            raise KeyError("flow target sidecar requires data.scenario_id.")
        if isinstance(scenario_ids, str):
            return [scenario_ids]
        if isinstance(scenario_ids, Sequence):
            return [str(item) for item in scenario_ids]
        return [str(scenario_ids)]

    def _sidecar_path_for_scenario(self, scenario_id: str) -> Path:
        safe_hash = hashlib.sha1(str(scenario_id).encode("utf-8")).hexdigest()
        return self._flow_target_sidecar_root() / f"{safe_hash}.pt"

    def _metadata_for_sidecar(self, scenario_id: str) -> Dict[str, Any]:
        return {
            "version": 2,
            "scenario_id": str(scenario_id),
            "fingerprint": self._flow_target_sidecar_fingerprint,
        }

    @staticmethod
    def _cpu_detach_tree(value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.detach().cpu().contiguous()
        if isinstance(value, dict):
            return {key: FlowTokenProcessor._cpu_detach_tree(item) for key, item in value.items()}
        return value

    def _training_sidecar_payload(
        self,
        *,
        scenario_id: str,
        tokenized_map: Dict[str, Tensor],
        agent_features: Dict[str, Tensor],
    ) -> Dict[str, Any]:
        map_keys = ["token_idx"]
        agent_keys = [
            "flow_train_mask",
            "flow_train_clean_norm",
            "flow_train_clean_metric_norm",
            "flow_train_loss_mask",
        ]
        return {
            "metadata": self._metadata_for_sidecar(scenario_id),
            "map": {
                key: self._cpu_detach_tree(tokenized_map[key])
                for key in map_keys
                if key in tokenized_map
            },
            "agent": {
                key: self._cpu_detach_tree(agent_features[key])
                for key in agent_keys
                if key in agent_features
            },
        }

    def _write_training_sidecar(
        self,
        *,
        data: HeteroData,
        tokenized_map: Dict[str, Tensor],
        agent_features: Dict[str, Tensor],
    ) -> None:
        scenario_ids = self._scenario_ids_from_data(data)
        if len(scenario_ids) != 1:
            raise ValueError(
                "Flow target sidecar generation requires exactly one scenario, "
                f"got {len(scenario_ids)}."
            )
        scenario_id = scenario_ids[0]
        path = self._sidecar_path_for_scenario(scenario_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._training_sidecar_payload(
            scenario_id=scenario_id,
            tokenized_map=tokenized_map,
            agent_features=agent_features,
        )
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(path)

    def build_training_sidecar(
        self,
        data: HeteroData,
    ) -> ProcessedBatch:
        """Compute and persist one deterministic training sidecar."""

        if not self.training:
            raise RuntimeError("Sidecar generation requires the token processor in train mode.")
        tokenized_map, agent_features = self._compute_online(data)
        self._write_training_sidecar(
            data=data,
            tokenized_map=tokenized_map,
            agent_features=agent_features,
        )
        return tokenized_map, agent_features

    def _load_training_sidecar_batch(
        self,
        data: HeteroData,
    ) -> ProcessedBatch:
        payload = getattr(data, "flow_target_sidecar_payload", None)
        if payload is None:
            raise RuntimeError(
                "Flow target sidecars must be loaded by the training DataLoader. "
                "Rebuild and verify the cache with scripts/data/prepare_data.sh."
            )
        scenario_ids = self._scenario_ids_from_data(data)
        num_graphs = len(scenario_ids)
        if num_graphs <= 0:
            raise ValueError("Flow target sidecar batch contains no scenarios.")

        metadata = payload.get("metadata", {})
        fingerprints = metadata.get("fingerprint")
        if isinstance(fingerprints, str):
            fingerprints = [fingerprints]
        if fingerprints is None or len(fingerprints) != num_graphs or any(
            str(item) != self._flow_target_sidecar_fingerprint for item in fingerprints
        ):
            raise ValueError(
                "Preloaded flow target sidecar fingerprint mismatch: "
                f"expected={self._flow_target_sidecar_fingerprint}, actual={fingerprints}"
            )

        metadata_scenario_ids = metadata.get("scenario_id")
        if isinstance(metadata_scenario_ids, str):
            metadata_scenario_ids = [metadata_scenario_ids]
        if metadata_scenario_ids is None or len(metadata_scenario_ids) != num_graphs or any(
            str(actual) != str(expected)
            for actual, expected in zip(metadata_scenario_ids, scenario_ids)
        ):
            raise ValueError(
                "Preloaded flow target sidecar scenario mismatch: "
                f"expected={scenario_ids}, actual={metadata_scenario_ids}"
            )
        if metadata.get("flow_row_order") != FLOW_TARGET_SIDECAR_ROW_ORDER_ANCHOR_MAJOR:
            raise ValueError(
                "Flow target sidecar rows must use anchor-major ordering, got "
                f"{metadata.get('flow_row_order')!r}."
            )

        map_payload = payload["map"]
        agent_payload = payload["agent"]
        row_keys = [
            "flow_train_clean_norm",
            "flow_train_clean_metric_norm",
            "flow_train_loss_mask",
        ]

        device = data["agent"]["position"].device
        # The sidecar carries the map token ids; the geometry and the categorical
        # attributes come from the SMART cache, as in TokenProcessor.tokenize_map.
        polylines = data["map_save"]
        attributes = data["pt_token"]
        tokenized_map = {
            "token_idx": map_payload["token_idx"].to(device=device, non_blocking=True),
            "token_traj_src": self.map_token_traj_src,
            "position": polylines["traj_pos"][:, 0].contiguous(),
            "orientation": polylines["traj_theta"],
            "batch": attributes["batch"],
        }
        for field in self.MAP_TOKEN_INDEX_FIELDS:
            tokenized_map[field] = attributes[field].long()
        if tokenized_map["token_idx"].shape[0] != tokenized_map["position"].shape[0]:
            raise ValueError(
                "Flow target sidecar map count does not match the SMART cache: "
                f"tokens={tokenized_map['token_idx'].shape[0]}, "
                f"map_elements={tokenized_map['position'].shape[0]}."
            )

        context = cached_context_features(data["agent"])
        flow_train_mask = agent_payload["flow_train_mask"].to(
            device=device,
            non_blocking=True,
        )
        agent_type = data["agent"]["type"]
        agent_shape = data["agent"]["shape"]
        agent_features = {
            "type": agent_type,
            "id": data["agent"]["id"],
            "shape": agent_shape,
            "ego_mask": data["agent"]["role"][:, 0],
            "batch": data["agent"]["batch"],
            "num_graphs": num_graphs,
            **{
                key: context[key]
                for key in (
                    "ctx_sampled_pos",
                    "ctx_sampled_heading",
                    "ctx_fine_base_pos",
                    "ctx_fine_base_heading",
                    "ctx_fine_pos",
                    "ctx_fine_heading",
                    "ctx_fine_valid",
                    "ctx_valid",
                )
            },
            "flow_train_mask": flow_train_mask,
        }
        if flow_train_mask.shape[0] != agent_type.shape[0]:
            raise ValueError(
                "Flow target sidecar agent count does not match the SMART cache: "
                f"mask_agents={flow_train_mask.shape[0]}, "
                f"cache_agents={agent_type.shape[0]}."
            )

        expected_row_count = int(flow_train_mask.long().sum().item())
        for key in row_keys:
            value = agent_payload[key].to(device=device, non_blocking=True)
            if expected_row_count != int(value.shape[0]):
                raise ValueError(
                    f"Preloaded flow target sidecar row count mismatch for {key}: "
                    f"mask_count={expected_row_count}, value_rows={int(value.shape[0])}."
                )
            agent_features[key] = value

        anchor_major_mask = flow_train_mask.transpose(0, 1)
        num_anchor = int(flow_train_mask.shape[1])
        agent_features["flow_train_agent_type"] = agent_type.unsqueeze(0).expand(
            num_anchor,
            -1,
        )[anchor_major_mask]
        agent_features["flow_train_agent_length"] = agent_shape[:, 0].unsqueeze(0).expand(
            num_anchor,
            -1,
        )[anchor_major_mask]
        return tokenized_map, agent_features

    def _build_flow_targets(
        self,
        data: HeteroData,
        agent_features: Dict[str, Tensor],
        processed_agent: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Build per-anchor futures and metadata needed for training/evaluation.

        Args:
            data: Raw scene batch.
            agent_features: Agent-state feature dict at coarse timesteps.
            processed_agent: Dict of preprocessed real positions and headings.

        Returns:
            Dict[str, Tensor]:
                Agent-state feature dict with flow-related fields added.
        """
        valid = processed_agent["valid"]
        pos = processed_agent["pos"]
        heading = processed_agent["heading"]

        context = cached_context_features(data["agent"])
        ctx_valid = context["ctx_valid"]

        num_agent = pos.shape[0]
        device = pos.device
        dtype = pos.dtype
        num_anchor = FLOW_TRAIN_ANCHOR_COUNT
        raw_current_steps = [
            self.shift * (anchor_idx + 2)
            for anchor_idx in range(num_anchor)
        ]

        agent_features.update(
            {
                key: context[key]
                for key in (
                    "ctx_sampled_pos",
                    "ctx_sampled_heading",
                    "ctx_fine_base_pos",
                    "ctx_fine_base_heading",
                    "ctx_fine_pos",
                    "ctx_fine_heading",
                    "ctx_fine_valid",
                    "ctx_valid",
                )
            }
        )

        if self.training:
            agent_features = self._build_kinematic_flow_train_targets_batched(
                agent_features=agent_features,
                pos=pos,
                heading=heading,
                valid=valid,
                ctx_valid=ctx_valid,
                raw_current_steps=raw_current_steps,
                dtype=dtype,
                device=device,
            )
            for key in [
                "valid_mask",
                "gt_pos",
                "gt_heading",
            ]:
                agent_features.pop(key, None)
            return agent_features

        flow_eval_mask = torch.zeros(num_agent, num_anchor, device=device, dtype=torch.bool)
        flow_eval_chunks: List[Tensor] = []
        flow_eval_metric_chunks: List[Tensor] = []
        flow_eval_agent_type_chunks: List[Tensor] = []
        flow_eval_agent_length_chunks: List[Tensor] = []
        for anchor_offset, raw_step in enumerate(raw_current_steps):
            current_valid = valid[:, raw_step]
            future_valid = self._build_anchor_future_valid(valid=valid, raw_step=raw_step)
            anchor_mask = current_valid & future_valid
            flow_eval_mask[:, anchor_offset] = anchor_mask
            if not anchor_mask.any():
                continue

            flow_eval_agent_type_chunks.append(agent_features["type"][anchor_mask])
            flow_eval_agent_length_chunks.append(agent_features["shape"][anchor_mask, 0])
            flow_eval_clean_norm = self._build_anchor_clean_norm(
                pos=pos,
                heading=heading,
                current_pos=pos[:, raw_step],
                current_head=heading[:, raw_step],
                agent_type=agent_features["type"],
                agent_length=agent_features["shape"][:, 0],
                anchor_mask=anchor_mask,
                raw_step=raw_step,
            )
            flow_eval_chunks.append(flow_eval_clean_norm)
            flow_eval_metric_chunks.append(
                self._build_anchor_clean_norm(
                    pos=pos,
                    heading=heading,
                    current_pos=pos[:, raw_step],
                    current_head=heading[:, raw_step],
                    agent_type=agent_features["type"],
                    agent_length=agent_features["shape"][:, 0],
                    anchor_mask=anchor_mask,
                    raw_step=raw_step,
                    force_pose_space=True,
                )
            )

        agent_features.update(
            self._build_anchor_rollout_init_states(
                data=data,
                valid=valid,
                pos=pos,
                heading=heading,
                raw_current_steps=raw_current_steps,
            )
        )
        agent_features.update(
            {
                "flow_eval_mask": flow_eval_mask,
                "flow_eval_clean_norm": self._concat_flow_chunks(
                    chunks=flow_eval_chunks,
                    dtype=dtype,
                    device=device,
                ),
                "flow_eval_clean_metric_norm": self._concat_flow_chunks(
                    chunks=flow_eval_metric_chunks,
                    dtype=dtype,
                    device=device,
                    target_dim=POSE_FLOW_DIM,
                ),
                "flow_eval_agent_type": self._concat_vector_chunks(
                    chunks=flow_eval_agent_type_chunks,
                    dtype=agent_features["type"].dtype,
                    device=device,
                ),
                "flow_eval_agent_length": self._concat_vector_chunks(
                    chunks=flow_eval_agent_length_chunks,
                    dtype=dtype,
                    device=device,
                ),
            }
        )
        return agent_features

    def _build_anchor_rollout_init_states(
        self,
        data: HeteroData,
        valid: Tensor,
        pos: Tensor,
        heading: Tensor,
        raw_current_steps: List[int],
    ) -> Dict[str, Tensor]:
        """Build anchor-wise 10Hz state pairs for self-forced rollout."""
        device = pos.device
        num_raw_steps = int(pos.shape[1])
        anchor_raw_steps = torch.tensor(
            raw_current_steps,
            device=device,
            dtype=torch.long,
        ).clamp(max=num_raw_steps - 1)
        pair_offsets = torch.tensor([-1, 0], device=device, dtype=torch.long)
        pair_idx = (anchor_raw_steps.view(-1, 1) + pair_offsets.view(1, -1)).clamp(
            min=0
        )
        return {
            "sf_anchor_fine_pos_pair": pos[:, pair_idx],
            "sf_anchor_fine_head_pair": heading[:, pair_idx],
            "sf_anchor_fine_valid_pair": valid[:, pair_idx],
            "sf_anchor_z": data["agent"]["position"][:, anchor_raw_steps, 2],
        }

    def _build_kinematic_flow_train_targets_batched(
        self,
        agent_features: Dict[str, Tensor],
        pos: Tensor,
        heading: Tensor,
        valid: Tensor,
        ctx_valid: Tensor,
        raw_current_steps: List[int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Dict[str, Tensor]:
        """Build targets for all control-space train anchors in one batch.

        Each anchor's future prefix length is preserved via its ``future_loss_mask``
        row, and anchor/agent ordering is kept even after applying the round-trip
        keep mask.
        """
        num_agent = pos.shape[0]
        num_anchor = len(raw_current_steps)
        flow_train_mask = torch.zeros(num_agent, num_anchor, device=device, dtype=torch.bool)

        candidate_anchor_offsets: List[Tensor] = []
        candidate_agent_indices: List[Tensor] = []
        candidate_current_pos: List[Tensor] = []
        candidate_current_head: List[Tensor] = []
        candidate_future_pos: List[Tensor] = []
        candidate_future_head: List[Tensor] = []
        candidate_future_loss_mask: List[Tensor] = []

        for anchor_offset, raw_step in enumerate(raw_current_steps):
            current_valid = valid[:, raw_step]
            future_loss_mask = self._build_anchor_future_loss_mask(valid=valid, raw_step=raw_step)
            train_anchor_mask = current_valid & future_loss_mask.any(dim=1)
            if not train_anchor_mask.any():
                continue

            selected_agent_index = train_anchor_mask.nonzero(as_tuple=False).flatten()
            selected_current_pos = pos[selected_agent_index, raw_step]
            selected_current_head = heading[selected_agent_index, raw_step]
            selected_future_loss_mask = future_loss_mask[selected_agent_index]
            future_pos, future_head = self._build_selected_anchor_future_window(
                pos=pos,
                heading=heading,
                selected_agent_index=selected_agent_index,
                selected_current_pos=selected_current_pos,
                selected_current_head=selected_current_head,
                raw_step=raw_step,
                future_loss_mask=selected_future_loss_mask,
            )

            candidate_anchor_offsets.append(
                torch.full(
                    (selected_agent_index.shape[0],),
                    anchor_offset,
                    device=device,
                    dtype=torch.long,
                )
            )
            candidate_agent_indices.append(selected_agent_index)
            candidate_current_pos.append(selected_current_pos)
            candidate_current_head.append(selected_current_head)
            candidate_future_pos.append(future_pos)
            candidate_future_head.append(future_head)
            candidate_future_loss_mask.append(selected_future_loss_mask)

        if len(candidate_agent_indices) == 0:
            self._assert_flow_train_anchor_context_valid(
                flow_train_mask=flow_train_mask,
                ctx_valid=ctx_valid,
            )
            agent_features.update(
                {
                    "flow_train_mask": flow_train_mask,
                    "flow_train_clean_norm": torch.zeros(
                        (0, self.flow_window_steps, self.flow_target_dim),
                        device=device,
                        dtype=dtype,
                    ),
                    "flow_train_clean_metric_norm": torch.zeros(
                        (0, self.flow_window_steps, POSE_FLOW_DIM),
                        device=device,
                        dtype=dtype,
                    ),
                    "flow_train_loss_mask": torch.zeros(
                        (0, self.flow_window_steps),
                        device=device,
                        dtype=torch.bool,
                    ),
                    "flow_train_agent_type": torch.zeros(
                        (0,),
                        device=device,
                        dtype=agent_features["type"].dtype,
                    ),
                    "flow_train_agent_length": torch.zeros((0,), device=device, dtype=dtype),
                }
            )
            return agent_features

        anchor_offsets = torch.cat(candidate_anchor_offsets, dim=0)
        agent_indices = torch.cat(candidate_agent_indices, dim=0)
        current_pos = torch.cat(candidate_current_pos, dim=0)
        current_head = torch.cat(candidate_current_head, dim=0)
        future_pos = torch.cat(candidate_future_pos, dim=0)
        future_head = torch.cat(candidate_future_head, dim=0)
        future_loss_mask = torch.cat(candidate_future_loss_mask, dim=0)
        agent_type = agent_features["type"][agent_indices]
        agent_length = agent_features["shape"][agent_indices, 0]

        flow_train_clean_norm, round_trip_error_m = build_rolling_control_target_with_round_trip_error(
            future_pos=future_pos,
            future_head=future_head,
            current_pos=current_pos,
            current_head=current_head,
            agent_type=agent_type,
            agent_length=agent_length,
            pos_scale_m=self.control_pos_scale_m,
            vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
            pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
            cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
            vehicle_no_slip_point_ratio=self.control_vehicle_no_slip_point_ratio,
            cyclist_no_slip_point_ratio=self.control_cyclist_no_slip_point_ratio,
        )
        keep_mask = self._build_control_round_trip_keep_mask(
            round_trip_error_m=round_trip_error_m,
            future_loss_mask=future_loss_mask,
        )

        kept_agent_indices = agent_indices[keep_mask]
        kept_anchor_offsets = anchor_offsets[keep_mask]
        flow_train_mask[kept_agent_indices, kept_anchor_offsets] = True
        self._assert_flow_train_anchor_context_valid(
            flow_train_mask=flow_train_mask,
            ctx_valid=ctx_valid,
        )

        flow_train_clean_norm = flow_train_clean_norm[keep_mask]
        future_loss_mask = future_loss_mask[keep_mask]
        current_pos = current_pos[keep_mask]
        current_head = current_head[keep_mask]
        future_pos = future_pos[keep_mask]
        future_head = future_head[keep_mask]
        agent_type = agent_type[keep_mask]
        agent_length = agent_length[keep_mask]
        flow_train_metric_norm = self._build_pose_space_target_from_future_window(
            future_pos=future_pos,
            future_head=future_head,
            current_pos=current_pos,
            current_head=current_head,
        )

        agent_features.update(
            {
                "flow_train_mask": flow_train_mask,
                "flow_train_clean_norm": flow_train_clean_norm,
                "flow_train_clean_metric_norm": flow_train_metric_norm,
                "flow_train_loss_mask": future_loss_mask,
                "flow_train_agent_type": agent_type,
                "flow_train_agent_length": agent_length,
            }
        )
        return agent_features

    def _build_selected_anchor_future_window(
        self,
        pos: Tensor,
        heading: Tensor,
        selected_agent_index: Tensor,
        selected_current_pos: Tensor,
        selected_current_head: Tensor,
        raw_step: int,
        future_loss_mask: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Build the valid-prefix future window for the selected anchor-agent rows."""
        num_selected = selected_agent_index.shape[0]
        expected_shape = (num_selected, self.flow_window_steps)
        if tuple(future_loss_mask.shape) != expected_shape:
            raise ValueError(
                "future_loss_mask shape must match selected anchors and flow_window_steps: "
                f"expected={expected_shape}, actual={tuple(future_loss_mask.shape)}."
            )
        future_loss_mask = future_loss_mask.to(device=pos.device, dtype=torch.bool)
        valid_step_count = future_loss_mask.long().sum(dim=1)
        if bool((valid_step_count <= 0).any().item()):
            raise ValueError("future_loss_mask must contain at least one valid future step per anchor.")

        future_start = raw_step + 1
        future_pos = selected_current_pos.unsqueeze(1).expand(-1, self.flow_window_steps, -1).clone()
        future_head = selected_current_head.unsqueeze(1).expand(-1, self.flow_window_steps).clone()

        available_len = min(self.flow_window_steps, max(0, pos.shape[1] - future_start))
        if available_len > 0:
            step_slice = slice(future_start, future_start + available_len)
            future_pos[:, :available_len] = pos[selected_agent_index, step_slice]
            future_head[:, :available_len] = heading[selected_agent_index, step_slice]

        last_valid_index = valid_step_count - 1
        last_valid_pos = future_pos.gather(
            dim=1,
            index=last_valid_index.view(-1, 1, 1).expand(-1, 1, future_pos.shape[-1]),
        ).squeeze(1)
        last_valid_head = future_head.gather(
            dim=1,
            index=last_valid_index.view(-1, 1),
        ).squeeze(1)
        invalid_future_mask = ~future_loss_mask
        future_pos = torch.where(
            invalid_future_mask.unsqueeze(-1),
            last_valid_pos.unsqueeze(1),
            future_pos,
        )
        future_head = torch.where(
            invalid_future_mask,
            last_valid_head.unsqueeze(1),
            future_head,
        )
        return future_pos, future_head

    def _build_pose_space_target_from_future_window(
        self,
        future_pos: Tensor,
        future_head: Tensor,
        current_pos: Tensor,
        current_head: Tensor,
    ) -> Tensor:
        future_pos_local, future_head_local = transform_to_local(
            pos_global=future_pos,
            head_global=future_head,
            pos_now=current_pos,
            head_now=current_head,
        )
        return torch.stack(
            [
                future_pos_local[..., 0] / 20.0,
                future_pos_local[..., 1] / 20.0,
                future_head_local.cos(),
                future_head_local.sin(),
            ],
            dim=-1,
        )

    def _build_control_round_trip_keep_mask(
        self,
        round_trip_error_m: Tensor,
        future_loss_mask: Tensor,
    ) -> Tensor:
        """Keep only anchors whose control round-trip position error is within the configured limit."""
        if round_trip_error_m.ndim != 2:
            raise ValueError(
                "round_trip_error_m must have shape [n_valid_anchor, flow_window_steps], "
                f"got {tuple(round_trip_error_m.shape)}."
            )
        if tuple(future_loss_mask.shape) != tuple(round_trip_error_m.shape):
            raise ValueError(
                "future_loss_mask shape must match round_trip_error_m: "
                f"expected={tuple(round_trip_error_m.shape)}, actual={tuple(future_loss_mask.shape)}."
            )
        if round_trip_error_m.shape[0] == 0:
            return torch.zeros((0,), device=round_trip_error_m.device, dtype=torch.bool)

        mask = future_loss_mask.to(device=round_trip_error_m.device, dtype=torch.bool)
        masked_error_m = torch.where(
            mask,
            round_trip_error_m,
            torch.zeros_like(round_trip_error_m),
        )
        max_position_error_m = masked_error_m.max(dim=1).values
        return max_position_error_m <= self.control_round_trip_max_position_error_m

    def _assert_flow_train_anchor_context_valid(
        self,
        flow_train_mask: Tensor,
        ctx_valid: Tensor,
    ) -> None:
        """Check that the current 0.5s context tokens of the selected flow training anchors are valid."""
        if flow_train_mask.numel() == 0:
            return

        required_ctx_steps = flow_train_mask.shape[1] + 1
        if ctx_valid.shape[1] < required_ctx_steps:
            raise ValueError(
                "Flow train context validity check requires one leading context token "
                f"plus all anchors: required={required_ctx_steps}, actual={ctx_valid.shape[1]}."
            )

        anchor_ctx_valid = ctx_valid[:, 1:required_ctx_steps]
        invalid_anchor_mask = flow_train_mask & ~anchor_ctx_valid
        if invalid_anchor_mask.any():
            invalid_count = int(invalid_anchor_mask.sum().item())
            selected_count = int(flow_train_mask.sum().item())
            raise ValueError(
                "Flow train invariant violated: selected training anchors include invalid "
                "current 0.5s context tokens. "
                f"invalid_count={invalid_count}, selected_count={selected_count}."
            )

    def _build_anchor_future_valid(self, valid: Tensor, raw_step: int) -> Tensor:
        future_loss_mask = self._build_anchor_future_loss_mask(valid=valid, raw_step=raw_step)
        return future_loss_mask.all(dim=1)

    def _build_anchor_future_loss_mask(self, valid: Tensor, raw_step: int) -> Tensor:
        """Build the future loss mask according to the current configuration.

        Args:
            valid: Validity per agent and step.
                Shape ``[n_agent, n_step]``.
            raw_step: 10Hz step index of the current coarse anchor.

        Returns:
            Tensor:
                Whether each future step is used in the loss.
                Shape ``[n_agent, flow_window_steps]``.
        """
        if self.use_prefix_valid_future_loss_mask:
            return self._build_prefix_valid_future_loss_mask(valid=valid, raw_step=raw_step)
        return self._build_full_window_future_loss_mask(valid=valid, raw_step=raw_step)

    def _build_full_window_future_loss_mask(self, valid: Tensor, raw_step: int) -> Tensor:
        """Build the loss mask only when the entire future window is valid (legacy behavior).

        Args:
            valid: Validity per agent and step.
                Shape ``[n_agent, n_step]``.
            raw_step: 10Hz step index of the current coarse anchor.

        Returns:
            Tensor:
                Whether each future step is used in the loss.
                Shape ``[n_agent, flow_window_steps]``.
                All steps are ``True`` only for agents whose entire future is valid.
        """
        future_start = raw_step + 1
        # future_loss_mask: [n_agent, flow_window_steps]
        future_loss_mask = torch.zeros(
            (valid.shape[0], self.flow_window_steps),
            device=valid.device,
            dtype=torch.bool,
        )
        available_len = min(self.flow_window_steps, max(0, valid.shape[1] - future_start))
        if available_len != self.flow_window_steps:
            return future_loss_mask

        # available_future_valid: [n_agent, flow_window_steps]
        available_future_valid = valid[:, future_start : future_start + available_len].bool()
        full_future_valid = available_future_valid.all(dim=1)
        future_loss_mask[full_future_valid] = True
        return future_loss_mask

    def _build_prefix_valid_future_loss_mask(self, valid: Tensor, raw_step: int) -> Tensor:
        """Build the loss mask only over the contiguously valid span starting from the near future.

        Args:
            valid: Validity per agent and step.
                Shape ``[n_agent, n_step]``.
            raw_step: 10Hz step index of the current coarse anchor.

        Returns:
            Tensor:
                Whether each future step is used in the loss.
                Shape ``[n_agent, flow_window_steps]``.
                ``True`` only from ``raw_step + 1`` up to just before the first
                invalid step. All ``False`` if the first future step is invalid.
        """
        future_start = raw_step + 1
        # future_loss_mask: [n_agent, flow_window_steps]
        future_loss_mask = torch.zeros(
            (valid.shape[0], self.flow_window_steps),
            device=valid.device,
            dtype=torch.bool,
        )
        available_len = min(self.flow_window_steps, max(0, valid.shape[1] - future_start))
        if available_len <= 0:
            return future_loss_mask

        # available_future_valid: [n_agent, available_len]
        available_future_valid = valid[:, future_start : future_start + available_len].bool()
        # prefix_valid: [n_agent, available_len]
        prefix_valid = available_future_valid.to(dtype=torch.long).cumprod(dim=1).bool()
        future_loss_mask[:, :available_len] = prefix_valid
        return future_loss_mask

    def _build_anchor_clean_norm(
        self,
        pos: Tensor,
        heading: Tensor,
        current_pos: Tensor,
        current_head: Tensor,
        agent_type: Tensor,
        agent_length: Tensor | None,
        anchor_mask: Tensor,
        raw_step: int,
        future_loss_mask: Tensor | None = None,
        return_round_trip_error: bool = False,
        force_pose_space: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        """Build future targets using only the agents actually used at this anchor.

        Args:
            pos: Preprocessed center positions, shape ``[n_agent, n_step, 2]``.
            heading: Preprocessed headings, shape ``[n_agent, n_step]``.
            current_pos: Current coarse anchor center, shape ``[n_agent, 2]``.
            current_head: Current coarse anchor heading, shape ``[n_agent]``.
            agent_type: Agent type, shape ``[n_agent]``.
            agent_length: WOMD box length, shape ``[n_agent]``.
            anchor_mask: Whether this anchor is actually used for training or
                evaluation, shape ``[n_agent]``.
            raw_step: 10Hz step index of the current coarse anchor.
            future_loss_mask: Future steps included in the loss.
                Shape ``[n_valid_anchor, flow_window_steps]``.
                If None, the full window is used.
            return_round_trip_error: Whether to also return the reconstruction
                position error of the control-space labels.
            force_pose_space: Enable to build raw-GT pose-space targets even
                during control-space training, for use as open-loop metric ground
                truth.

        Returns:
            Tensor | Tuple[Tensor, Tensor]:
                Normalized future targets.
                Shape is ``[n_valid_anchor, flow_window_steps, 4]`` in pose-space
                and ``[n_valid_anchor, flow_window_steps, 3]`` in control-space.
                If ``return_round_trip_error=True``, also returns the
                reconstruction error in meters
                ``[n_valid_anchor, flow_window_steps]`` as the second value.
        """
        if force_pose_space and return_round_trip_error:
            raise ValueError("force_pose_space cannot be combined with return_round_trip_error.")
        num_valid_anchor = int(anchor_mask.sum().item())
        if num_valid_anchor == 0:
            target_dim = POSE_FLOW_DIM if force_pose_space else self.flow_target_dim
            empty_target = pos.new_zeros((0, self.flow_window_steps, target_dim))
            if return_round_trip_error:
                return empty_target, pos.new_zeros((0, self.flow_window_steps))
            return empty_target

        selected_current_pos = current_pos[anchor_mask]
        selected_current_head = current_head[anchor_mask]
        selected_agent_type = agent_type[anchor_mask]
        selected_agent_length = agent_length[anchor_mask] if agent_length is not None else None
        future_start = raw_step + 1
        future_end = future_start + self.flow_window_steps

        if future_loss_mask is None:
            if future_end > pos.shape[1]:
                raise ValueError(
                    "Requested flow future window exceeds the available sequence length: "
                    f"raw_step={raw_step}, flow_window_steps={self.flow_window_steps}, "
                    f"n_step={pos.shape[1]}."
                )
            # future_pos: [n_valid_anchor, flow_window_steps, 2]
            future_pos = pos[anchor_mask, future_start:future_end]
            # future_head: [n_valid_anchor, flow_window_steps]
            future_head = heading[anchor_mask, future_start:future_end]
        else:
            expected_shape = (num_valid_anchor, self.flow_window_steps)
            if tuple(future_loss_mask.shape) != expected_shape:
                raise ValueError(
                    "future_loss_mask shape must match selected anchors and flow_window_steps: "
                    f"expected={expected_shape}, actual={tuple(future_loss_mask.shape)}."
                )
            future_loss_mask = future_loss_mask.to(device=pos.device, dtype=torch.bool)
            valid_step_count = future_loss_mask.long().sum(dim=1)
            if bool((valid_step_count <= 0).any().item()):
                raise ValueError("future_loss_mask must contain at least one valid future step per anchor.")

            # future_pos: [n_valid_anchor, flow_window_steps, 2]
            future_pos = selected_current_pos.unsqueeze(1).expand(-1, self.flow_window_steps, -1).clone()
            # future_head: [n_valid_anchor, flow_window_steps]
            future_head = selected_current_head.unsqueeze(1).expand(-1, self.flow_window_steps).clone()

            available_len = min(self.flow_window_steps, max(0, pos.shape[1] - future_start))
            if available_len > 0:
                future_pos[:, :available_len] = pos[anchor_mask, future_start : future_start + available_len]
                future_head[:, :available_len] = heading[anchor_mask, future_start : future_start + available_len]

            last_valid_index = valid_step_count - 1
            # last_valid_pos: [n_valid_anchor, 2]
            last_valid_pos = future_pos.gather(
                dim=1,
                index=last_valid_index.view(-1, 1, 1).expand(-1, 1, future_pos.shape[-1]),
            ).squeeze(1)
            # last_valid_head: [n_valid_anchor]
            last_valid_head = future_head.gather(
                dim=1,
                index=last_valid_index.view(-1, 1),
            ).squeeze(1)
            invalid_future_mask = ~future_loss_mask
            future_pos = torch.where(
                invalid_future_mask.unsqueeze(-1),
                last_valid_pos.unsqueeze(1),
                future_pos,
            )
            future_head = torch.where(
                invalid_future_mask,
                last_valid_head.unsqueeze(1),
                future_head,
            )

        if not force_pose_space:
            if return_round_trip_error:
                return build_rolling_control_target_with_round_trip_error(
                    future_pos=future_pos,
                    future_head=future_head,
                    current_pos=selected_current_pos,
                    current_head=selected_current_head,
                    agent_type=selected_agent_type,
                    agent_length=selected_agent_length,
                    pos_scale_m=self.control_pos_scale_m,
                    vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
                    pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
                    cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
                    vehicle_no_slip_point_ratio=self.control_vehicle_no_slip_point_ratio,
                    cyclist_no_slip_point_ratio=self.control_cyclist_no_slip_point_ratio,
                )
            return build_rolling_control_target(
                future_pos=future_pos,
                future_head=future_head,
                current_pos=selected_current_pos,
                current_head=selected_current_head,
                agent_type=selected_agent_type,
                agent_length=selected_agent_length,
                pos_scale_m=self.control_pos_scale_m,
                vehicle_yaw_scale_rad=self.control_vehicle_yaw_scale_rad,
                pedestrian_yaw_scale_rad=self.control_pedestrian_yaw_scale_rad,
                cyclist_yaw_scale_rad=self.control_cyclist_yaw_scale_rad,
                vehicle_no_slip_point_ratio=self.control_vehicle_no_slip_point_ratio,
                cyclist_no_slip_point_ratio=self.control_cyclist_no_slip_point_ratio,
            )

        if return_round_trip_error:
            raise ValueError("return_round_trip_error cannot be requested for pose metrics.")

        future_pos_local, future_head_local = transform_to_local(
            pos_global=future_pos,
            head_global=future_head,
            pos_now=selected_current_pos,
            head_now=selected_current_head,
        )
        return torch.stack(
            [
                future_pos_local[..., 0] / 20.0,
                future_pos_local[..., 1] / 20.0,
                future_head_local.cos(),
                future_head_local.sin(),
            ],
            dim=-1,
        )

    def _concat_flow_chunks(
        self,
        chunks: List[Tensor],
        dtype: torch.dtype,
        device: torch.device,
        target_dim: int | None = None,
    ) -> Tensor:
        """Concatenate flow target chunks into one tensor, handling the empty case.

        Args:
            chunks: Target chunks built at each anchor.
                Each element has shape ``[n_valid_anchor, 20, 4]``.
            dtype: Dtype of the returned tensor.
            device: Device of the returned tensor.

        Returns:
            Tensor:
                Concatenated targets, shape ``[n_total_valid_anchor, 20, 4]``.
                Returns an empty ``[0, 20, 4]`` tensor if there are no valid anchors.
        """
        if target_dim is None:
            target_dim = self.flow_target_dim
        if len(chunks) == 0:
            return torch.zeros((0, self.flow_window_steps, target_dim), device=device, dtype=dtype)
        return torch.cat(chunks, dim=0)

    def _concat_mask_chunks(
        self,
        chunks: List[Tensor],
        device: torch.device,
    ) -> Tensor:
        """Concatenate per-future-step loss mask chunks into one tensor.

        Args:
            chunks: Mask chunks selected at each anchor.
                Each element has shape ``[n_valid_anchor, flow_window_steps]``.
            device: Device of the returned tensor.

        Returns:
            Tensor:
                Concatenated mask.
                Shape ``[n_total_valid_anchor, flow_window_steps]``.
        """
        if len(chunks) == 0:
            return torch.zeros((0, self.flow_window_steps), device=device, dtype=torch.bool)
        return torch.cat([chunk.to(device=device, dtype=torch.bool) for chunk in chunks], dim=0)

    def _concat_vector_chunks(
        self,
        chunks: List[Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        """Concatenate a list of 1-D chunks into a single vector.

        Args:
            chunks: Each chunk has shape ``[n_valid_anchor]``.
            dtype: Dtype of the returned tensor.
            device: Device of the returned tensor.

        Returns:
            Tensor:
                Concatenated vector, shape ``[n_total_valid_anchor]``.
        """
        if len(chunks) == 0:
            return torch.zeros((0,), device=device, dtype=dtype)
        return torch.cat([chunk.to(device=device, dtype=dtype) for chunk in chunks], dim=0)

    def _concat_matrix_chunks(
        self,
        chunks: List[Tensor],
        width: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        """Concatenate a list of 2-D chunks into a single matrix.

        Args:
            chunks: Each chunk has shape ``[n_valid_anchor, width]``.
            width: Width of the last axis.
            dtype: Dtype of the returned tensor.
            device: Device of the returned tensor.

        Returns:
            Tensor:
                Concatenated matrix, shape ``[n_total_valid_anchor, width]``.
        """
        if len(chunks) == 0:
            return torch.zeros((0, width), device=device, dtype=dtype)
        return torch.cat([chunk.to(device=device, dtype=dtype) for chunk in chunks], dim=0)

    def _wrap_angle(self, angle: Tensor) -> Tensor:
        """Wrap angles to the ``[-pi, pi]`` range.

        Args:
            angle: Angle tensor of arbitrary shape.

        Returns:
            Tensor: Wrapped angles of the same shape.
        """
        return torch.atan2(angle.sin(), angle.cos())
