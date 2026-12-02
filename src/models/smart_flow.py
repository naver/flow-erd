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

import copy
import gc
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Sequence

import torch
import torch.nn as nn
from hydra.core.hydra_config import HydraConfig
from lightning import LightningModule
from omegaconf import OmegaConf
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR

from src.metrics.min_ade import minADE
from src.metrics.sim_agents_metrics import SimAgentsMetrics
from src.metrics.sim_agents_submission import SimAgentsSubmission
from src.metrics.wosac_distribution_metrics import (
    WOSACDistributionMetrics,
    log_and_reset_wosac_distribution_metric,
    update_wosac_distribution_metric_from_model,
)
from src.metrics.flow_metrics import (
    WeightedMeanMetric,
    ade_future,
    fde_future,
    flow_matching_loss,
    yaw_ade_future,
    yaw_fde_future,
)
from src.models.self_forced_path_flow import (
    build_anchor_normalized_committed_path,
    build_packed_normalized_committed_control,
    get_anchor0_valid_mask,
)
from src.models.self_forced_dmd_guidance import (
    active_control_dmd_surrogate_loss,
    build_active_control_mask,
    build_clean_dmd_direction,
    resolve_self_forced_entropy_beta,
)
from src.models.self_forced_update_separation import (
    assert_no_module_gradients,
    clear_module_gradients,
    detach_tensor_tree,
    module_gradients_disabled,
)
from src.models.self_forced_estimator_warmup import (
    is_self_forced_warmup_zone_step,
    resolve_self_forced_zone_steps,
)
from src.models.self_forced_middle_trainable import (
    apply_self_forced_middle_trainable,
)
from src.controls.kinematics import build_control_consumer_config
from src.models.smart_flow_decoder import SMARTFlowDecoder
from src.tokens.flow_token_processor import FlowTokenProcessor
from src.common.flow_horizon import format_flow_horizon_tag
from src.waymo.ego3d_visualization import render_evaluation_video
from src.waymo.submission import get_scenario_id_int_tensor, get_scenario_rollouts


def warmup_cosine_ratio(step: int, warmup_steps: int, total_steps: int, min_ratio: float) -> float:
    """Learning-rate multiplier at ``step`` (counted from 1).

    The multiplier rises linearly from ``min_ratio`` to 1 across the warm-up,
    then follows half a cosine back down to ``min_ratio``, which it reaches at
    ``total_steps`` and keeps from there on. Empty phases are clamped so that
    neither division is by zero.
    """
    span = 1.0 - min_ratio
    if step < warmup_steps:
        return min_ratio + span * step / max(warmup_steps, 1)
    progress = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
    return min_ratio + 0.5 * span * (1.0 + math.cos(math.pi * progress))


def _run_video_dir() -> Path:
    """Folder for evaluation videos: ``videos`` inside the Hydra run directory."""
    run_dir = HydraConfig.get().runtime.output_dir
    return Path(run_dir) / "videos"


def _rollout_kwargs(data, pred_traj: Tensor, pred_z: Tensor, pred_head: Tensor) -> Dict[str, Any]:
    """Keyword arguments naming one batch of rollouts and the agents they belong to.

    The submission writer and the per-scenario grouping both take exactly this set.
    """
    agent = data["agent"]
    return {
        "pred_traj": pred_traj,
        "pred_z": pred_z,
        "pred_head": pred_head,
        "agent_id": agent["id"],
        "agent_batch": agent["batch"],
    }


class SMARTFlow(LightningModule):

    def __init__(
        self,
        model_config,
        manual_gradient_clip_val: float | None = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.num_historical_steps = model_config.decoder.num_historical_steps
        self.flow_window_steps = int(model_config.flow_window_steps)
        self.sample_steps = int(model_config.sample_steps)
        self.flow_horizon_tag = format_flow_horizon_tag(self.flow_window_steps)
        # Optimizer schedule, read by configure_optimizers: peak rate, floor ratio, warm-up length.
        self.lr = model_config.lr
        self.lr_min_ratio = model_config.lr_min_ratio
        self.lr_warmup_steps = model_config.lr_warmup_steps
        self.log_epoch = -1
        self.val_open_loop = model_config.val_open_loop
        token_processor_config = build_control_consumer_config(
            model_config.token_processor,
            model_config,
        )
        token_processor_config["flow_window_steps"] = self.flow_window_steps
        self.token_processor = FlowTokenProcessor(**token_processor_config)
        decoder_config = build_control_consumer_config(
            model_config.decoder,
            model_config,
        )
        decoder_config["flow_window_steps"] = self.flow_window_steps
        decoder_config["sample_steps"] = self.sample_steps

        self.encoder = SMARTFlowDecoder(**decoder_config)

        self.minADE = minADE()
        self.minADE_predict = minADE()
        self.sim_agents_metrics = SimAgentsMetrics("val_closed")
        self.sim_agents_submission = SimAgentsSubmission(**model_config.sim_agents_submission)
        wosac_distribution_type_scale = getattr(
            model_config,
            "wosac_distribution_type_scale",
            None,
        )
        self.wosac_distribution_metrics = WOSACDistributionMetrics(
            prefix="val_closed",
            type_scale=wosac_distribution_type_scale,
        )
        self.test_wosac_distribution_metrics = WOSACDistributionMetrics(
            prefix="test",
            type_scale=wosac_distribution_type_scale,
        )

        self.n_rollout_closed_val = model_config.n_rollout_closed_val
        self.closed_loop_metric_name = "val_closed/sim_agents_2025/realism_meta_metric"
        self.val_closed_minade_name = (
            f"val_closed/sim_agents_2025/minADE_best_of_n_rollout_closed_val"
        )
        self.validation_seed = int(model_config.validation_seed)
        # Video rendering scope: batches, scenarios per batch, rollouts per scenario.
        self.n_vis_batch, self.n_vis_scenario, self.n_vis_rollout = (
            model_config.n_vis_batch,
            model_config.n_vis_scenario,
            model_config.n_vis_rollout,
        )
        self.vis_ghost_gt = bool(getattr(model_config, "vis_ghost_gt", True))
        self.scorer_scene_num = int(model_config.scorer_scene_num)
        if self.scorer_scene_num < 0:
            raise ValueError("scorer_scene_num must be non-negative.")
        self._scorer_batch_count = 0
        self._scorer_scene_num_last_key: tuple[int, int, int] | None = None
        self._scorer_val_limit_last_key: tuple[int, int | float, int] | None = None
        self._fit_time_original_limit_val_batches: int | float | None = None
        self._fit_time_checkpoint_only_validation_enabled = False
        self.open_metric_names = {
            "ade": f"ADE{self.flow_horizon_tag}",
            "fde": f"FDE{self.flow_horizon_tag}",
            "yaw_ade": f"yaw_ADE{self.flow_horizon_tag}",
            "yaw_fde": f"yaw_FDE{self.flow_horizon_tag}",
        }
        self.train_open_metric_names = {
            "ade": self.open_metric_names["ade"],
            "fde": self.open_metric_names["fde"],
            "yaw_ade": f"ADEyaw{self.flow_horizon_tag}",
            "yaw_fde": f"FDEyaw{self.flow_horizon_tag}",
        }
        self._train_open_epoch_log_names = (
            "train/loss",
            "train/loss_fm",
            f"train/{self.train_open_metric_names['ade']}",
            f"train/{self.train_open_metric_names['fde']}",
            f"train/{self.train_open_metric_names['yaw_ade']}",
            f"train/{self.train_open_metric_names['yaw_fde']}",
        )
        self.register_buffer(
            "_train_open_epoch_metric_sums",
            torch.zeros(len(self._train_open_epoch_log_names), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_train_open_epoch_metric_counts",
            torch.zeros(len(self._train_open_epoch_log_names), dtype=torch.float32),
            persistent=False,
        )

        self.video_dir = _run_video_dir()

        self.rollout_sampling = model_config.rollout_sampling

        self.self_forced_config = getattr(model_config, "self_forced", None)
        self.self_forced_enabled = bool(
            self.self_forced_config is not None
            and getattr(self.self_forced_config, "enabled", False)
        )
        self.self_forced_path_step_size = (
            float(getattr(self.self_forced_config, "path_step_size", 0.05))
            if self.self_forced_config is not None
            else 0.05
        )
        self.self_forced_entropy_beta = resolve_self_forced_entropy_beta(
            self.self_forced_config,
        )
        self.self_forced_direction_normalizer_eps = 0.05
        self.self_forced_cadence = (
            max(1, int(getattr(self.self_forced_config, "cadence", 1)))
            if self.self_forced_config is not None
            else 1
        )
        _explicit_estimator_lr = None
        if self.self_forced_config is not None:
            _explicit_estimator_lr = getattr(self.self_forced_config, "estimator_lr", None)
            if _explicit_estimator_lr is None:
                _explicit_estimator_lr = getattr(
                    self.self_forced_config,
                    "generated_estimator_lr",
                    None,
                )
        if _explicit_estimator_lr is not None and float(_explicit_estimator_lr) > 0.0:
            self.self_forced_estimator_lr = float(_explicit_estimator_lr)
        else:
            self.self_forced_estimator_lr = self.lr
        self.self_forced_generated_estimator_lr = self.self_forced_estimator_lr
        (
            self.self_forced_warmup_zone_steps,
            self.self_forced_joint_zone_steps,
        ) = resolve_self_forced_zone_steps(self.self_forced_config)
        self._sf_zone_step = 0
        self.self_forced_generated_estimator_init_path = (
            str(getattr(self.self_forced_config, "generated_estimator_init_path", "") or "")
            if self.self_forced_config is not None
            else ""
        )
        self.self_forced_initialize_aux_on_fit_start = (
            bool(getattr(self.self_forced_config, "initialize_aux_from_generator_on_fit_start", True))
            if self.self_forced_config is not None
            else True
        )
        self.self_forced_gradient_clip_val = (
            None
            if manual_gradient_clip_val is None
            else float(manual_gradient_clip_val)
        )
        self.self_forced_ema_weight = (
            float(getattr(self.self_forced_config, "ema_weight", 0.99))
            if self.self_forced_config is not None
            else 0.99
        )
        self.self_forced_ema_start_step = (
            max(0, int(getattr(self.self_forced_config, "ema_start_step", 50)))
            if self.self_forced_config is not None
            else 50
        )
        self.self_forced_use_ema = (
            bool(getattr(self.self_forced_config, "use_ema", True))
            if self.self_forced_config is not None
            else True
        )
        self.self_forced_sampling = OmegaConf.merge(
            self.rollout_sampling,
            getattr(self.self_forced_config, "sampling", {}),
        )
        self.self_forced_target_teacher = None
        self.self_forced_generated_estimator = None
        self.self_forced_generator_ema = None
        self._self_forced_aux_loaded_from_checkpoint = False
        self._self_forced_generator_ema_loaded_from_checkpoint = False
        self._self_forced_backward_context: Dict[str, Tensor] | None = None
        self._automatic_open_loop_has_target_since_step = False
        self._automatic_open_loop_has_target_pending: list[tuple[Tensor, Any | None]] = []
        self._skip_next_automatic_optimizer_step = False
        if self.self_forced_enabled:
            if not (0.0 <= self.self_forced_ema_weight < 1.0):
                raise ValueError(
                    "self_forced.ema_weight must be in [0, 1), "
                    f"got {self.self_forced_ema_weight}."
                )
            self.automatic_optimization = False
            self.strict_loading = False
            self.self_forced_target_teacher = copy.deepcopy(self.encoder)
            self.self_forced_target_teacher.requires_grad_(False)
            self.self_forced_generated_estimator = copy.deepcopy(self.encoder)
            self.self_forced_generator_ema = copy.deepcopy(self.encoder)
            self.self_forced_generator_ema.requires_grad_(False)
            self.self_forced_generator_ema.eval()
            self.register_buffer(
                "self_forced_generator_update_count",
                torch.zeros((), dtype=torch.long),
                persistent=True,
            )
            self.register_buffer(
                "self_forced_generator_ema_ready",
                torch.zeros((), dtype=torch.bool),
                persistent=True,
            )
        self._apply_self_forced_middle_trainable()

        self.val_open_epoch_metrics = nn.ModuleDict(
            {
                self.open_metric_names["ade"]: WeightedMeanMetric(),
                self.open_metric_names["fde"]: WeightedMeanMetric(),
                self.open_metric_names["yaw_ade"]: WeightedMeanMetric(),
                self.open_metric_names["yaw_fde"]: WeightedMeanMetric(),
            }
        )

    def _should_enable_fit_time_checkpoint_only_validation(self) -> bool:
        """Decide whether to reduce fit-time validation to checkpoint scoring only.

        Returns:
            bool:
                ``True`` if all of the following hold:
                1) open-loop validation is not enabled alongside it
                2) not in submission-saving mode
                3) the number of batches used for the Fast WOSAC score is at least 1
        """
        return (
            not self.val_open_loop
            and not self.sim_agents_submission.is_active
            and self._scorer_batch_count > 0
        )

    def _resolve_val_batch_size(self) -> int | None:
        """Safely read the validation batch size from the current trainer datamodule."""
        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return None
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None:
            return None
        val_batch_size = getattr(datamodule, "val_batch_size", None)
        if not isinstance(val_batch_size, int) or val_batch_size <= 0:
            return None
        return int(val_batch_size)

    def _derive_scorer_batch_count(self) -> None:
        """Derive the per-rank scorer batch count from the global scene target."""
        scorer_scene_num = self.scorer_scene_num
        self._scorer_batch_count = 0
        if scorer_scene_num <= 0:
            return

        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return

        world_size = int(getattr(trainer, "world_size", 1) or 1)
        if world_size <= 0:
            world_size = 1

        val_batch_size = self._resolve_val_batch_size()
        if val_batch_size is None:
            return

        per_rank_scenes = math.ceil(scorer_scene_num / world_size)
        self._scorer_batch_count = max(
            1,
            math.ceil(per_rank_scenes / val_batch_size),
        )

        current_key = (scorer_scene_num, world_size, val_batch_size)
        if self._scorer_scene_num_last_key == current_key:
            return
        self._scorer_scene_num_last_key = current_key
        if getattr(trainer, "is_global_zero", True):
            print(
                "[scorer_scene_num] Setting Fast WOSAC sim_agents_2025 scorer batch count to "
                f"scorer_batches_per_rank={self._scorer_batch_count} "
                f"(requested_scenes={scorer_scene_num}, world_size={world_size}, "
                f"val_batch_size={val_batch_size}).",
                flush=True,
            )

    def _estimate_val_batches_per_rank(self) -> int | None:
        """Estimate the number of validation batches runnable on the current rank."""
        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return None
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None:
            return None
        val_dataset = getattr(datamodule, "val_dataset", None)
        if val_dataset is None:
            return None
        try:
            dataset_len = int(len(val_dataset))
        except (TypeError, ValueError):
            return None
        if dataset_len <= 0:
            return None
        val_batch_size = self._resolve_val_batch_size()
        if val_batch_size is None:
            return None

        world_size = int(getattr(trainer, "world_size", 1) or 1)
        if world_size <= 0:
            world_size = 1
        global_rank = int(getattr(trainer, "global_rank", 0) or 0)
        shard_size, remainder = divmod(dataset_len, world_size)
        rank_samples = shard_size + int(global_rank < remainder)
        return max(1, math.ceil(rank_samples / val_batch_size))

    def _ensure_validation_limit_reaches_scorer_batches(self) -> None:
        """Adjust the val loop cap so the Fast WOSAC scorer reaches the requested scene count."""
        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return
        target_batches = self._scorer_batch_count
        if target_batches <= 0:
            return

        limit_val_batches = getattr(trainer, "limit_val_batches", None)
        if isinstance(limit_val_batches, bool) or limit_val_batches is None:
            return

        resolved_batches: int | None = None
        if isinstance(limit_val_batches, int):
            if limit_val_batches <= 0:
                return
            resolved_batches = int(limit_val_batches)
        elif isinstance(limit_val_batches, float):
            if limit_val_batches <= 0.0:
                return
            if limit_val_batches >= 1.0:
                return
            total_batches = self._estimate_val_batches_per_rank()
            if total_batches is None:
                return
            resolved_batches = int(total_batches * limit_val_batches)
        else:
            return

        if resolved_batches >= target_batches:
            return

        old_limit = limit_val_batches
        trainer.limit_val_batches = target_batches
        current_key = (target_batches, old_limit, resolved_batches)
        if self._scorer_val_limit_last_key == current_key:
            return
        self._scorer_val_limit_last_key = current_key
        if getattr(trainer, "is_global_zero", True):
            print(
                "[scorer_scene_num] Raising trainer.limit_val_batches from "
                f"{old_limit} to {target_batches} so the Fast WOSAC scorer evaluates "
                f"up to the requested scene count (previous resolved_val_batches={resolved_batches}).",
                flush=True,
            )

    def _configure_fast_wosac_validation_scope(self) -> None:
        """Align the scorer scene count and the validation loop cap together."""
        self._derive_scorer_batch_count()
        self._ensure_validation_limit_reaches_scorer_batches()

    def _apply_fit_time_validation_batch_limit(self) -> None:
        """Change trainer settings so fit-time validation runs only the first few batches.

        Called once at the start of training.
        Leaves the user-provided config file untouched and only temporarily
        modifies the validation batch limit on the live trainer object.

        Returns:
            None
        """
        if not self._should_enable_fit_time_checkpoint_only_validation():
            self._fit_time_checkpoint_only_validation_enabled = False
            return

        if self.trainer is None:
            return

        if self._fit_time_original_limit_val_batches is None:
            self._fit_time_original_limit_val_batches = self.trainer.limit_val_batches

        target_batches = self._scorer_batch_count
        self.trainer.limit_val_batches = target_batches
        self._fit_time_checkpoint_only_validation_enabled = True

    def _restore_fit_time_validation_batch_limit(self) -> None:
        """Restore the trainer's validation batch limit to its original value after training.

        Returns:
            None
        """
        if self.trainer is None:
            self._fit_time_checkpoint_only_validation_enabled = False
            return

        if self._fit_time_original_limit_val_batches is not None:
            self.trainer.limit_val_batches = self._fit_time_original_limit_val_batches

        self._fit_time_original_limit_val_batches = None
        self._fit_time_checkpoint_only_validation_enabled = False

    def _should_compute_closed_loop_minade(self) -> bool:
        """Decide whether to compute closed-loop minADE in the current validation.

        During fast fit-time validation, keep only the Fast WOSAC score used for
        checkpoint selection and skip the minADE computation.

        Returns:
            bool:
                ``True`` if minADE should be computed.
        """
        return not self._fit_time_checkpoint_only_validation_enabled

    def _get_video_logger(self):
        if self.trainer is not None:
            for logger in getattr(self.trainer, "loggers", []):
                if hasattr(logger, "log_video"):
                    return logger
        if hasattr(self.logger, "log_video"):
            return self.logger
        return None

    def _get_scenario_flow_preview(
        self,
        agent_id: Tensor,
        agent_batch: Tensor,
        scenario_index: int,
        flow_preview: Dict[str, Tensor] | None,
    ) -> Dict[str, object] | None:
        if flow_preview is None:
            return None

        scenario_mask = agent_batch == scenario_index
        if not scenario_mask.any():
            return None

        return {
            "object_id": agent_id[scenario_mask].detach().cpu().numpy(),
            "traj": flow_preview["traj"][scenario_mask].detach().cpu().numpy(),
            "valid": flow_preview["valid"][scenario_mask].detach().cpu().numpy(),
        }

    def _build_open_loop_metric_dict(
        self,
        pred_clean_norm: Tensor,
        target_clean_norm: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Dict[str, Tensor]:
        """Compute open-loop position and heading errors over valid future steps.

        Args:
            pred_clean_norm: Normalized future produced by the model.
                Shape ``[n_valid_anchor, flow_window_steps, 4]``.
            target_clean_norm: Ground-truth normalized future.
                Shape ``[n_valid_anchor, flow_window_steps, 4]``.
            valid_mask: Future steps to include in the metrics.
                Shape ``[n_valid_anchor, flow_window_steps]``.
                If None, all steps are used.

        Returns:
            Dict[str, Tensor]:
                Position errors in meters and heading errors in degrees.
        """
        metric_mask = valid_mask.detach() if valid_mask is not None else None
        with torch.no_grad():
            return {
                self.open_metric_names["ade"]: ade_future(
                    pred_clean_norm.detach(),
                    target_clean_norm.detach(),
                    valid_mask=metric_mask,
                ),
                self.open_metric_names["fde"]: fde_future(
                    pred_clean_norm.detach(),
                    target_clean_norm.detach(),
                    valid_mask=metric_mask,
                ),
                self.open_metric_names["yaw_ade"]: yaw_ade_future(
                    pred_clean_norm.detach(),
                    target_clean_norm.detach(),
                    valid_mask=metric_mask,
                ),
                self.open_metric_names["yaw_fde"]: yaw_fde_future(
                    pred_clean_norm.detach(),
                    target_clean_norm.detach(),
                    valid_mask=metric_mask,
                ),
            }

    @staticmethod
    def _has_open_loop_loss_targets(pred_dict: Dict[str, Tensor]) -> bool:
        """Check whether any future targets actually feed into the open-loop FM loss."""
        pred_norm = pred_dict["flow_pred_norm"]
        target_norm = pred_dict["flow_target_norm"]
        if pred_norm.numel() == 0 or target_norm.numel() == 0:
            return False
        loss_mask = pred_dict.get("flow_loss_mask")
        if loss_mask is None:
            return True
        return bool(loss_mask.to(device=pred_norm.device, dtype=torch.bool).any().item())

    def _build_trainable_connected_zero_loss(self, module: nn.Module | None = None) -> Tensor:
        """Build a scalar zero loss connected to the trainable parameter graph."""
        zero_loss: Tensor | None = None
        parameter_source = module if module is not None else self
        for param in parameter_source.parameters():
            if not param.requires_grad:
                continue
            term = param.sum() * 0.0
            zero_loss = term if zero_loss is None else zero_loss + term
        if zero_loss is None:
            return torch.zeros((), device=self.device, requires_grad=True)
        return zero_loss

    @staticmethod
    def _first_parameter_device(module: nn.Module) -> torch.device:
        """Return the device of the first parameter in the module."""
        for param in module.parameters():
            return param.device
        return torch.device("cpu")

    def _optimizer_parameter_device(self, optimizer) -> torch.device:
        """Return the device of the first parameter managed by the optimizer."""
        raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        for group in getattr(raw_optimizer, "param_groups", []):
            for param in group.get("params", []):
                return param.device
        return self._first_parameter_device(self)

    @staticmethod
    def _distributed_available_and_initialized() -> bool:
        """Check whether torch.distributed all-reduce is available."""
        distributed = getattr(torch, "distributed", None)
        return bool(
            distributed is not None
            and distributed.is_available()
            and distributed.is_initialized()
        )

    def _sync_distributed_bool_any(
        self,
        value: bool,
        *,
        device: torch.device | None = None,
    ) -> bool:
        """Synchronize across all DDP ranks and return whether any rank is True."""
        sync_device = device if device is not None else self._first_parameter_device(self)
        flag = torch.tensor(int(bool(value)), device=sync_device, dtype=torch.long)
        if self._distributed_available_and_initialized():
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(flag.item())

    def _start_distributed_bool_any(
        self,
        value: bool,
        *,
        device: torch.device | None = None,
    ) -> tuple[Tensor, Any | None]:
        """Start a DDP any-bool sync and return async work so it can overlap with backward if possible."""
        sync_device = device if device is not None else self._first_parameter_device(self)
        flag = torch.tensor(int(bool(value)), device=sync_device, dtype=torch.long)
        if self._distributed_available_and_initialized():
            work = torch.distributed.all_reduce(
                flag,
                op=torch.distributed.ReduceOp.MAX,
                async_op=True,
            )
            return flag, work
        return flag, None

    @staticmethod
    def _finish_distributed_bool_any(pending: tuple[Tensor, Any | None]) -> bool:
        """Wait on the _start_distributed_bool_any result and return it as a Python bool."""
        flag, work = pending
        if work is not None:
            work.wait()
        return bool(flag.item())

    def _accumulate_open_loop_train_epoch_metrics(
        self,
        *,
        total_loss: Tensor,
        fm_loss: Tensor,
        open_metric_dict: Dict[str, Tensor],
        sample_count: int,
    ) -> None:
        """Accumulate open-loop train metrics locally for an end-of-epoch global average.

        DDP-syncing all logging metrics at every train step triggers a small
        collective per batch. Leave the training loss/backward path untouched;
        accumulate only detached scalar values into buffers and synchronize
        once at the end of the epoch.
        """
        weight = float(max(int(sample_count), 0))
        if weight <= 0.0:
            return
        values = [
            total_loss.detach(),
            fm_loss.detach(),
        ]
        if open_metric_dict:
            values.extend(
                [
                    open_metric_dict[self.open_metric_names["ade"]].detach(),
                    open_metric_dict[self.open_metric_names["fde"]].detach(),
                    open_metric_dict[self.open_metric_names["yaw_ade"]].detach(),
                    open_metric_dict[self.open_metric_names["yaw_fde"]].detach(),
                ]
            )
        else:
            zero = total_loss.detach().new_zeros(())
            values.extend([zero, zero, zero, zero])
        value_tensor = torch.stack(
            [
                value.to(
                    device=self._train_open_epoch_metric_sums.device,
                    dtype=torch.float32,
                ).reshape(())
                for value in values
            ]
        )
        weight_tensor = value_tensor.new_full(value_tensor.shape, weight)
        if not open_metric_dict:
            weight_tensor[2:] = 0.0
        self._train_open_epoch_metric_sums += value_tensor * weight_tensor
        self._train_open_epoch_metric_counts += weight_tensor

    def _reset_open_loop_train_epoch_metrics(self) -> None:
        self._train_open_epoch_metric_sums.zero_()
        self._train_open_epoch_metric_counts.zero_()

    def _compute_and_reset_open_loop_train_epoch_metrics(self) -> Dict[str, Tensor]:
        """Sum the accumulated train metrics across all DDP ranks and return epoch averages."""
        packed = torch.cat(
            [
                self._train_open_epoch_metric_sums.detach().clone(),
                self._train_open_epoch_metric_counts.detach().clone(),
            ],
            dim=0,
        )
        self._reset_open_loop_train_epoch_metrics()
        if self._distributed_available_and_initialized():
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)

        n_metric = len(self._train_open_epoch_log_names)
        sums = packed[:n_metric]
        counts = packed[n_metric:]
        metrics: Dict[str, Tensor] = {}
        for idx, name in enumerate(self._train_open_epoch_log_names):
            count = counts[idx]
            if bool((count > 0).item()):
                metrics[name] = sums[idx] / count.clamp_min(1.0)
        return metrics

    def _log_open_loop_train_epoch_metrics(self) -> None:
        """Log only exact end-of-epoch train metrics to W&B, without per-step global syncs."""
        if self.self_forced_enabled:
            # Self-forced epochs do not use the open-loop pretrain metric
            # accumulator for optimization. Avoid an extra epoch-boundary DDP
            # collective here; Lightning handles the self-forced train logs.
            self._reset_open_loop_train_epoch_metrics()
            return
        metrics = self._compute_and_reset_open_loop_train_epoch_metrics()
        if not metrics or not self.trainer.is_global_zero:
            return
        loggers = getattr(self.trainer, "loggers", None)
        if loggers is None:
            logger = getattr(self.trainer, "logger", None)
            loggers = [logger] if logger is not None else []
        metrics_to_log = {
            name: float(value.detach().cpu().item())
            for name, value in metrics.items()
        }
        for logger in loggers:
            if logger is not None:
                logger.log_metrics(metrics_to_log, step=self.global_step)

    def _open_loop_denoise_metrics(
        self,
        pred_dict: Dict[str, Tensor],
        zero_loss_module: nn.Module | None = None,
    ) -> tuple[Tensor, Dict[str, Tensor], int, bool]:
        """Compute denoising-style validation scores and the valid sample count.

        Args:
            pred_dict: Output dict from the flow decoder.
                ``flow_pred_norm`` and ``flow_target_norm`` have shape
                ``[n_valid_anchor, flow_window_steps, 4]``.
                If ``flow_loss_mask`` is present, its shape is
                ``[n_valid_anchor, flow_window_steps]``.
            zero_loss_module: Trainable parameter source to attach a zero loss to
                when there are no valid targets. Defaults to the flow generator.

        Returns:
            tuple[Tensor, Dict[str, Tensor], int, bool]:
                Flow matching loss, metric dict in meter/degree units,
                number of valid anchors, and whether the loss has real targets.
        """
        loss_mask = pred_dict.get("flow_loss_mask")
        has_loss_targets = self._has_open_loop_loss_targets(pred_dict)
        if has_loss_targets:
            loss = flow_matching_loss(
                pred_dict["flow_pred_norm"],
                pred_dict["flow_target_norm"],
                valid_mask=loss_mask,
            )
        else:
            loss = self._build_trainable_connected_zero_loss(zero_loss_module or self.encoder)
        metric_pred_clean_norm = pred_dict.get(
            "flow_pred_clean_metric_norm",
            pred_dict["flow_pred_clean_norm"],
        )
        metric_target_clean_norm = pred_dict.get(
            "flow_clean_metric_norm",
            pred_dict["flow_clean_norm"],
        )
        metric_dict = self._build_open_loop_metric_dict(
            pred_clean_norm=metric_pred_clean_norm,
            target_clean_norm=metric_target_clean_norm,
            valid_mask=loss_mask,
        )
        sample_count = int(pred_dict["flow_clean_norm"].shape[0])
        return loss, metric_dict, sample_count, has_loss_targets

    def _update_weighted_validation_metrics(
        self,
        metric_store: nn.ModuleDict,
        metric_dict: Dict[str, Tensor],
        sample_count: int,
    ) -> None:
        """Accumulate batch means into the epoch state, weighted by valid sample count.

        Args:
            metric_store: Store holding ``WeightedMeanMetric`` instances.
            metric_dict: Scalar metric dict computed for this batch.
            sample_count: Number of anchors actually scored in this batch.
        """
        for metric_name, metric_value in metric_dict.items():
            metric_store[metric_name].update(metric_value.detach(), sample_count)

    def _compute_and_reset_validation_metrics(
        self,
        prefix: str,
        metric_store: nn.ModuleDict,
    ) -> Dict[str, Tensor]:
        """Compute the accumulated validation metrics, then reset for the next epoch.

        Args:
            prefix: Log name prefix.
            metric_store: Store holding ``WeightedMeanMetric`` instances.

        Returns:
            Dict[str, Tensor]: Final scalar metric dict keyed as ``prefix/metric_name``.
        """
        computed_metrics: Dict[str, Tensor] = {}
        for metric_name, metric in metric_store.items():
            computed_metrics[f"{prefix}/{metric_name}"] = metric.compute()
            metric.reset()
        return computed_metrics

    def _get_validation_batch_seed(self, batch_idx: int) -> int:
        """Build a seed so the same batch order yields the same open sample every epoch.

        Args:
            batch_idx: Current validation batch index.

        Returns:
            int: Fixed seed to use for this batch.
        """
        return self.validation_seed + int(batch_idx)

    def _make_closed_loop_seed(self, scenario_id: str, rollout_idx: int) -> int:
        """Mix the scenario string and rollout index into a seed that is stable anywhere.

        Args:
            scenario_id: Waymo scenario string.
            rollout_idx: Rollout index within the same scenario.

        Returns:
            int: Fixed non-negative seed in the 63-bit range.
        """
        seed_payload = (
            f"{self.validation_seed}:{scenario_id}:{int(rollout_idx)}".encode("utf-8")
        )
        digest = hashlib.blake2b(seed_payload, digest_size=8).digest()
        return int.from_bytes(digest, byteorder="little", signed=False) & 0x7FFF_FFFF_FFFF_FFFF

    def _get_closed_loop_scenario_seeds(
        self,
        scenario_ids: Sequence[str],
        rollout_idx: int,
        device: torch.device,
    ) -> Tensor:
        """Build closed-loop seeds for each scenario in the batch.

        Args:
            scenario_ids: Scenario strings of the current batch.
                Length is ``[n_scenario]``.
            rollout_idx: Rollout index within the same scenario.
            device: Device to place the seed tensor on.

        Returns:
            Tensor:
                Fixed per-scenario seeds.
                Shape is ``[n_scenario]``.
        """
        seed_rollout_idx, _ = self._get_closed_loop_antithetic_base_and_sign(rollout_idx)
        scenario_seeds = [
            self._make_closed_loop_seed(scenario_id=scenario_id, rollout_idx=seed_rollout_idx)
            for scenario_id in scenario_ids
        ]
        return torch.tensor(scenario_seeds, dtype=torch.long, device=device)

    def _get_closed_loop_antithetic_base_and_sign(self, rollout_idx: int) -> tuple[int, float]:
        """Map a rollout index to its antithetic-pair base index and noise sign."""
        rollout_idx = int(rollout_idx)
        n_rollout = int(self.n_rollout_closed_val)
        if n_rollout % 2 != 0:
            raise ValueError(
                "Closed-loop antithetic sampling requires an even "
                f"n_rollout_closed_val, got {n_rollout}."
            )
        pair_offset = n_rollout // 2
        if rollout_idx < pair_offset:
            return rollout_idx, 1.0
        return rollout_idx - pair_offset, -1.0

    def _get_closed_loop_scenario_noise_signs(
        self,
        scenario_ids: Sequence[str],
        rollout_idx: int,
        device: torch.device,
    ) -> Tensor:
        """Build closed-loop noise signs for each scenario in the batch."""
        _, noise_sign = self._get_closed_loop_antithetic_base_and_sign(rollout_idx)
        return torch.full(
            (len(scenario_ids),),
            float(noise_sign),
            dtype=torch.float32,
            device=device,
        )

    def _build_closed_loop_seed_table(
        self,
        scenario_ids: Sequence[str],
        rollout_indices: Sequence[int],
        device: torch.device,
    ) -> Tensor:
        """Collect scenario seeds for multiple rollouts at once.

        Args:
            scenario_ids: Scenario strings of the current batch.
                Length is ``[n_scenario]``.
            rollout_indices: Rollout indices to run together in this chunk.
                Length is ``[n_rollout_chunk]``.
            device: Device to place the seed tensor on.

        Returns:
            Tensor:
                Fixed per-rollout, per-scenario seed table.
                Shape is ``[n_rollout_chunk, n_scenario]``.
        """
        seed_rows = [
            self._get_closed_loop_scenario_seeds(
                scenario_ids=scenario_ids,
                rollout_idx=rollout_idx,
                device=device,
            )
            for rollout_idx in rollout_indices
        ]
        if len(seed_rows) == 0:
            return torch.zeros((0, len(scenario_ids)), dtype=torch.long, device=device)
        return torch.stack(seed_rows, dim=0)

    def _build_closed_loop_noise_sign_table(
        self,
        scenario_ids: Sequence[str],
        rollout_indices: Sequence[int],
        device: torch.device,
    ) -> Tensor:
        """Collect per-scenario noise signs for multiple rollouts at once."""
        sign_rows = [
            self._get_closed_loop_scenario_noise_signs(
                scenario_ids=scenario_ids,
                rollout_idx=rollout_idx,
                device=device,
            )
            for rollout_idx in rollout_indices
        ]
        if len(sign_rows) == 0:
            return torch.zeros((0, len(scenario_ids)), dtype=torch.float32, device=device)
        return torch.stack(sign_rows, dim=0)

    def _repeat_tensor_on_first_dim(self, tensor: Tensor, repeat_count: int) -> Tensor:
        """Repeat the first axis by the number of rollouts.

        Args:
            tensor: Source tensor. Shape is ``[n_item, ...]``.
            repeat_count: Number of repetitions.

        Returns:
            Tensor:
                Tensor expanded along the first axis only.
                Shape is ``[repeat_count * n_item, ...]``.
        """
        if repeat_count == 1:
            return tensor
        repeat_pattern = (repeat_count,) + (1,) * tensor.dim()
        return tensor.unsqueeze(0).repeat(repeat_pattern).flatten(0, 1).contiguous()

    def _expand_batch_index_for_rollouts(
        self,
        batch_index: Tensor,
        repeat_count: int,
        num_graphs: int,
    ) -> Tensor:
        """Offset batch indices so each rollout gets distinct scene indices.

        Args:
            batch_index: Original scene indices. Shape is ``[n_item]``.
            repeat_count: Number of rollouts to repeat.
            num_graphs: Number of scenes in the original batch.

        Returns:
            Tensor:
                New scene indices with the rollout axis folded in.
                Shape is ``[repeat_count * n_item]``.
        """
        if repeat_count == 1:
            return batch_index
        rollout_offsets = (
            torch.arange(repeat_count, device=batch_index.device, dtype=batch_index.dtype)
            * int(num_graphs)
        )
        expanded_batch = batch_index.unsqueeze(0).repeat(repeat_count, 1)
        expanded_batch = expanded_batch + rollout_offsets.unsqueeze(1)
        return expanded_batch.reshape(-1).contiguous()

    def _build_parallel_rollout_map_feature(
        self,
        map_feature: Dict[str, Tensor],
        repeat_count: int,
        num_graphs: int,
    ) -> Dict[str, Tensor]:
        """Expand map features into one large batch for parallel rollout execution.

        Args:
            map_feature: Map encoder output.
                ``pt_token`` and ``position`` are ``[n_map_token, ...]``,
                and ``batch`` is ``[n_map_token]``.
            repeat_count: Number of rollouts to run concurrently.
            num_graphs: Number of scenes in the original batch.

        Returns:
            Dict[str, Tensor]:
                Map features expanded over the rollout axis.
                The map token axis is ``[repeat_count * n_map_token, ...]``.
        """
        if repeat_count == 1:
            return map_feature
        expanded_map_feature = {
            "pt_token": self._repeat_tensor_on_first_dim(map_feature["pt_token"], repeat_count),
            "position": self._repeat_tensor_on_first_dim(map_feature["position"], repeat_count),
            "orientation": self._repeat_tensor_on_first_dim(
                map_feature["orientation"], repeat_count
            ),
            "batch": self._expand_batch_index_for_rollouts(
                map_feature["batch"],
                repeat_count=repeat_count,
                num_graphs=num_graphs,
            ),
        }
        if "light_type" in map_feature:
            expanded_map_feature["light_type"] = self._repeat_tensor_on_first_dim(
                map_feature["light_type"],
                repeat_count,
            )
        return expanded_map_feature

    def _build_parallel_rollout_agent_features(
        self,
        agent_features: Dict[str, Tensor],
        repeat_count: int,
        num_graphs: int,
    ) -> Dict[str, Tensor]:
        """Expand only the agent inputs needed for parallel rollout execution.

        Args:
            agent_features: Agent-state feature dict for evaluation.
                Agent-axis tensors are typically ``[n_agent, ...]``.
            repeat_count: Number of rollouts to run concurrently.
            num_graphs: Number of scenes in the original batch.

        Returns:
            Dict[str, Tensor]:
                Input dict expanded over the rollout axis.
                Agent-axis tensors are ``[repeat_count * n_agent, ...]``.
        """
        if repeat_count == 1:
            return agent_features

        runtime_agent_features = {
            "id": self._repeat_tensor_on_first_dim(agent_features["id"], repeat_count),
            "batch": self._expand_batch_index_for_rollouts(
                agent_features["batch"],
                repeat_count=repeat_count,
                num_graphs=num_graphs,
            ),
            "type": self._repeat_tensor_on_first_dim(agent_features["type"], repeat_count),
            "gt_pos_raw": self._repeat_tensor_on_first_dim(agent_features["gt_pos_raw"], repeat_count),
            "gt_head_raw": self._repeat_tensor_on_first_dim(
                agent_features["gt_head_raw"], repeat_count
            ),
            "gt_valid_raw": self._repeat_tensor_on_first_dim(
                agent_features["gt_valid_raw"], repeat_count
            ),
            "gt_pos": self._repeat_tensor_on_first_dim(agent_features["gt_pos"], repeat_count),
            "gt_heading": self._repeat_tensor_on_first_dim(
                agent_features["gt_heading"], repeat_count
            ),
            "valid_mask": self._repeat_tensor_on_first_dim(
                agent_features["valid_mask"], repeat_count
            ),
            "gt_z_raw": self._repeat_tensor_on_first_dim(agent_features["gt_z_raw"], repeat_count),
        }

        if "shape" in agent_features:
            runtime_agent_features["shape"] = self._repeat_tensor_on_first_dim(
                agent_features["shape"],
                repeat_count,
            )

        return runtime_agent_features

    def _build_parallel_rollout_cache(
        self,
        rollout_cache: Dict[str, object],
        repeat_count: int,
    ) -> Dict[str, object]:
        """Expand the agent-axis state of the rollout cache by the number of rollouts.

        Args:
            rollout_cache: Original cache built by ``prepare_inference_cache``.
                Agent-axis state tensors are ``[n_agent, ...]``.
            repeat_count: Number of rollouts to run concurrently.

        Returns:
            Dict[str, object]:
                Large cache for parallel rollout execution.
                Agent-axis state tensors are ``[repeat_count * n_agent, ...]``.
        """
        if repeat_count == 1:
            return rollout_cache

        feat_a_t_dict = rollout_cache["feat_a_t_dict"]
        expanded_feat_a_t_dict = {
            layer_idx: self._repeat_tensor_on_first_dim(layer_value, repeat_count)
            for layer_idx, layer_value in feat_a_t_dict.items()
        }

        expanded_cache = {
            "n_agent": int(rollout_cache["n_agent"]) * repeat_count,
            "n_step_future_10hz": int(rollout_cache["n_step_future_10hz"]),
            "n_step_future_2hz": int(rollout_cache["n_step_future_2hz"]),
            "max_context_steps": int(rollout_cache["max_context_steps"]),
            "pos_window": self._repeat_tensor_on_first_dim(rollout_cache["pos_window"], repeat_count),
            "head_window": self._repeat_tensor_on_first_dim(rollout_cache["head_window"], repeat_count),
            "head_vector_window": self._repeat_tensor_on_first_dim(
                rollout_cache["head_vector_window"], repeat_count
            ),
            "valid_window": self._repeat_tensor_on_first_dim(
                rollout_cache["valid_window"], repeat_count
            ),
            "fine_pos_window": self._repeat_tensor_on_first_dim(
                rollout_cache["fine_pos_window"], repeat_count
            ),
            "fine_head_window": self._repeat_tensor_on_first_dim(
                rollout_cache["fine_head_window"], repeat_count
            ),
            "fine_valid_window": self._repeat_tensor_on_first_dim(
                rollout_cache["fine_valid_window"], repeat_count
            ),
            "fine_base_pos_window": self._repeat_tensor_on_first_dim(
                rollout_cache["fine_base_pos_window"], repeat_count
            ),
            "fine_base_head_window": self._repeat_tensor_on_first_dim(
                rollout_cache["fine_base_head_window"], repeat_count
            ),
            "feat_a": self._repeat_tensor_on_first_dim(rollout_cache["feat_a"], repeat_count),
            "feat_a_now": self._repeat_tensor_on_first_dim(
                rollout_cache["feat_a_now"], repeat_count
            ),
            "feat_a_t_dict": expanded_feat_a_t_dict,
        }
        for key in [
            "exec_pos_pair_10hz",
            "exec_head_pair_10hz",
            "exec_valid_pair_10hz",
        ]:
            if key in rollout_cache:
                expanded_cache[key] = self._repeat_tensor_on_first_dim(
                    rollout_cache[key],
                    repeat_count,
                )
        return expanded_cache

    def _reshape_parallel_rollout_prediction(
        self,
        pred_tensor: Tensor,
        repeat_count: int,
        num_agent: int,
    ) -> Tensor:
        """Reshape parallel rollout output back to the original metric shape.

        Args:
            pred_tensor: Output with the rollout axis folded into the agent axis.
                Shape is ``[repeat_count * n_agent, ...]``.
            repeat_count: Number of rollouts in this chunk.
            num_agent: Number of agents in the original batch.

        Returns:
            Tensor:
                Output with the rollout axis separated again.
                Shape is ``[n_agent, repeat_count, ...]``.
        """
        pred_tensor = pred_tensor.reshape(repeat_count, num_agent, *pred_tensor.shape[1:])
        permute_order = (1, 0) + tuple(range(2, pred_tensor.dim()))
        return pred_tensor.permute(*permute_order).contiguous()

    def _run_parallel_rollout_chunk(
        self,
        rollout_encoder: SMARTFlowDecoder,
        data,
        agent_features: Dict[str, Tensor],
        map_feature: Dict[str, Tensor],
        rollout_cache: Dict[str, object],
        rollout_indices: Sequence[int],
        return_flow_2s_preview: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Dict[str, Tensor] | None]:
        """Run the given group of rollout indices as one large batch.

        Args:
            rollout_encoder: Generator that runs the rollout.
            data: Original batch from the dataloader.
            agent_features: Agent-state feature dict for evaluation.
                Agent-axis tensors are ``[n_agent, ...]``.
            map_feature: Map features encoded once.
                Map-token-axis tensors are ``[n_map_token, ...]``.
            rollout_cache: Original closed-loop cache.
            rollout_indices: Rollout indices to run together this time.
                Length is ``[n_rollout_chunk]``.

        Returns:
            tuple[Tensor, Tensor, Tensor, Dict[str, Tensor] | None]:
                Position, height, and heading predictions.
                Shapes are ``[n_agent, n_rollout_chunk, 80, 2]``,
                ``[n_agent, n_rollout_chunk, 80]``,
                and ``[n_agent, n_rollout_chunk, 80]`` respectively.
                The last value is an optional 2-second preview dict.
        """
        chunk_size = int(len(rollout_indices))
        scenario_device = agent_features["batch"].device
        if chunk_size == 1:
            scenario_sampling_seeds = self._get_closed_loop_scenario_seeds(
                scenario_ids=data["scenario_id"],
                rollout_idx=int(rollout_indices[0]),
                device=scenario_device,
            )
            scenario_sampling_signs = self._build_closed_loop_noise_sign_table(
                scenario_ids=data["scenario_id"],
                rollout_indices=rollout_indices,
                device=scenario_device,
            )
            scenario_sampling_signs = scenario_sampling_signs.reshape(-1).contiguous()
            pred = rollout_encoder.rollout_from_cache(
                rollout_cache=rollout_cache,
                agent_features=agent_features,
                map_feature=map_feature,
                sampling_scheme=self.rollout_sampling,
                scenario_sampling_seeds=scenario_sampling_seeds,
                scenario_sampling_signs=scenario_sampling_signs,
                return_flow_2s_preview=return_flow_2s_preview,
            )
            flow_preview = None
            if return_flow_2s_preview:
                flow_preview = {
                    "traj": pred["pred_flow_preview_traj"].unsqueeze(1),
                    "valid": pred["pred_flow_preview_valid"].unsqueeze(1),
                }
            return (
                pred["pred_traj_10hz"].unsqueeze(1),
                pred["pred_z_10hz"].unsqueeze(1),
                pred["pred_head_10hz"].unsqueeze(1),
                flow_preview,
            )

        num_agent = int(agent_features["batch"].shape[0])
        num_graphs = len(data["scenario_id"])
        scenario_seed_table = self._build_closed_loop_seed_table(
            scenario_ids=data["scenario_id"],
            rollout_indices=rollout_indices,
            device=scenario_device,
        )
        scenario_sign_table = self._build_closed_loop_noise_sign_table(
            scenario_ids=data["scenario_id"],
            rollout_indices=rollout_indices,
            device=scenario_device,
        )
        expanded_agent_features = self._build_parallel_rollout_agent_features(
            agent_features=agent_features,
            repeat_count=chunk_size,
            num_graphs=num_graphs,
        )
        expanded_map_feature = self._build_parallel_rollout_map_feature(
            map_feature=map_feature,
            repeat_count=chunk_size,
            num_graphs=num_graphs,
        )
        expanded_rollout_cache = self._build_parallel_rollout_cache(
            rollout_cache=rollout_cache,
            repeat_count=chunk_size,
        )
        pred = rollout_encoder.rollout_from_cache(
            rollout_cache=expanded_rollout_cache,
            agent_features=expanded_agent_features,
            map_feature=expanded_map_feature,
            sampling_scheme=self.rollout_sampling,
            scenario_sampling_seeds=scenario_seed_table.reshape(-1).contiguous(),
            scenario_sampling_signs=scenario_sign_table.reshape(-1).contiguous(),
            return_flow_2s_preview=return_flow_2s_preview,
        )
        flow_preview = None
        if return_flow_2s_preview:
            flow_preview = {
                "traj": self._reshape_parallel_rollout_prediction(
                    pred["pred_flow_preview_traj"],
                    repeat_count=chunk_size,
                    num_agent=num_agent,
                ),
                "valid": self._reshape_parallel_rollout_prediction(
                    pred["pred_flow_preview_valid"],
                    repeat_count=chunk_size,
                    num_agent=num_agent,
                ),
            }
        return (
            self._reshape_parallel_rollout_prediction(
                pred["pred_traj_10hz"],
                repeat_count=chunk_size,
                num_agent=num_agent,
            ),
            self._reshape_parallel_rollout_prediction(
                pred["pred_z_10hz"],
                repeat_count=chunk_size,
                num_agent=num_agent,
            ),
            self._reshape_parallel_rollout_prediction(
                pred["pred_head_10hz"],
                repeat_count=chunk_size,
                num_agent=num_agent,
            ),
            flow_preview,
        )

    def _build_rollout_chunk_size_candidates(self) -> list[int]:
        """Build candidate rollout chunk sizes from largest to smallest.

        Returns:
            list[int]:
                Candidate list from the most aggressive to the safest value.
                For example ``8 -> [8, 4, 2, 1]``.
        """
        chunk_sizes: list[int] = []
        current = max(1, int(self.n_rollout_closed_val))
        while True:
            if current not in chunk_sizes:
                chunk_sizes.append(current)
            if current == 1:
                break
            current = max(1, math.ceil(current / 2))
        return chunk_sizes

    def _is_cuda_out_of_memory(self, error: RuntimeError) -> bool:
        """Detect a CUDA out-of-memory error by string matching.

        Args:
            error: Exception caught while running the rollout.

        Returns:
            bool:
                ``True`` if it should be treated as out-of-memory.
        """
        error_message = str(error).lower()
        oom_patterns = (
            "out of memory",
            "cuda error: out of memory",
            "cublas_status_alloc_failed",
        )
        return any(pattern in error_message for pattern in oom_patterns)

    def _cleanup_after_rollout_oom(self) -> None:
        """Clean up leftover temporary memory after a failed parallel rollout attempt.

        Returns:
            None
        """
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _run_closed_loop_rollouts(
        self,
        rollout_encoder: SMARTFlowDecoder,
        data,
        agent_features,
        map_feature: Dict[str, Tensor],
        return_flow_2s_preview: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Dict[str, Tensor] | None]:
        """Generate all closed-loop rollouts of a batch in the largest possible chunks.

        By default all rollouts run as one large batch.
        On out-of-memory, the chunk size is automatically roughly halved and the
        run is retried while keeping the same result shape.

        Args:
            rollout_encoder: Generator that runs the rollout. In validation/test with
                EMA ready, the EMA Generator is passed in; before that, the online
                Generator is used.
            data: Original batch from the dataloader.
            agent_features: Agent-state feature dict for evaluation.
            map_feature: Map features encoded once.

        Returns:
            tuple[Tensor, Tensor, Tensor, Dict[str, Tensor] | None]:
                Position, height, and heading predictions.
                Shapes are ``[n_agent, n_rollout, 80, 2]``,
                ``[n_agent, n_rollout, 80]``,
                and ``[n_agent, n_rollout, 80]`` respectively.
                The last value is an optional 2-second preview dict.
        """
        rollout_cache = rollout_encoder.prepare_inference_cache(
            agent_features=agent_features,
            map_feature=map_feature,
        )
        rollout_indices = list(range(int(self.n_rollout_closed_val)))
        last_oom_error: RuntimeError | None = None

        for chunk_size in self._build_rollout_chunk_size_candidates():
            pred_traj_chunks: list[Tensor] = []
            pred_z_chunks: list[Tensor] = []
            pred_head_chunks: list[Tensor] = []
            flow_preview_traj_chunks: list[Tensor] = []
            flow_preview_valid_chunks: list[Tensor] = []
            try:
                for chunk_start in range(0, len(rollout_indices), chunk_size):
                    chunk_rollout_indices = rollout_indices[chunk_start : chunk_start + chunk_size]
                    chunk_pred_traj, chunk_pred_z, chunk_pred_head, chunk_flow_preview = self._run_parallel_rollout_chunk(
                        rollout_encoder=rollout_encoder,
                        data=data,
                        agent_features=agent_features,
                        map_feature=map_feature,
                        rollout_cache=rollout_cache,
                        rollout_indices=chunk_rollout_indices,
                        return_flow_2s_preview=return_flow_2s_preview,
                    )
                    pred_traj_chunks.append(chunk_pred_traj)
                    pred_z_chunks.append(chunk_pred_z)
                    pred_head_chunks.append(chunk_pred_head)
                    if return_flow_2s_preview and chunk_flow_preview is not None:
                        flow_preview_traj_chunks.append(chunk_flow_preview["traj"])
                        flow_preview_valid_chunks.append(chunk_flow_preview["valid"])
                flow_preview = None
                if return_flow_2s_preview:
                    flow_preview = {
                        "traj": torch.cat(flow_preview_traj_chunks, dim=1),
                        "valid": torch.cat(flow_preview_valid_chunks, dim=1),
                    }
                return (
                    torch.cat(pred_traj_chunks, dim=1),
                    torch.cat(pred_z_chunks, dim=1),
                    torch.cat(pred_head_chunks, dim=1),
                    flow_preview,
                )
            except RuntimeError as error:
                if (not self._is_cuda_out_of_memory(error)) or chunk_size == 1:
                    raise
                last_oom_error = error
                del pred_traj_chunks, pred_z_chunks, pred_head_chunks
                del flow_preview_traj_chunks, flow_preview_valid_chunks
                self._cleanup_after_rollout_oom()
                continue

        if last_oom_error is not None:
            raise last_oom_error
        raise RuntimeError("Unknown error occurred while running closed-loop rollouts.")

    def _update_closed_loop_metric_states(
        self,
        data,
        batch_idx: int,
        pred_traj: Tensor,
        pred_z: Tensor,
        pred_head: Tensor,
    ) -> object:
        scenario_rollouts = None
        self._last_vehicle_validity = None
        if self._should_compute_closed_loop_minade():
            self._update_closed_loop_minade(data, pred_traj)
        if batch_idx < self._scorer_batch_count:
            self._last_vehicle_validity = self.sim_agents_metrics.update_from_prediction_tensors(
                ground_truth_files=data["tfrecord_path"],
                agent_ids=data["agent"]["id"],
                scenario_of_agent=data["agent"]["batch"],
                rollout_xy=pred_traj,
                rollout_z=pred_z,
                rollout_heading=pred_head,
                return_vehicle_validity=True,
            )
        if batch_idx < self.n_vis_batch:
            scenario_rollouts = get_scenario_rollouts(
                scenario_id=get_scenario_id_int_tensor(data["scenario_id"], pred_traj.device),
                **_rollout_kwargs(data, pred_traj, pred_z, pred_head),
            )
        return scenario_rollouts

    def _update_closed_loop_minade(self, data, pred_traj: Tensor) -> None:
        """Feed one batch of closed-loop rollouts to the minADE accumulators.

        ``minADE`` scores every agent; ``minADE_predict`` only the tracks-to-predict
        subset, and is left untouched when the batch has none.
        """
        agent = data["agent"]
        future = slice(self.num_historical_steps, None)
        target = agent["position"][:, future, : pred_traj.shape[-1]]
        target_valid = agent["valid_mask"][:, future]
        self.minADE.update(pred=pred_traj, target=target, target_valid=target_valid)
        predict_mask = agent["role"][:, 2]  # tracks_to_predict
        if predict_mask.any():
            self.minADE_predict.update(
                pred=pred_traj,
                target=target,
                target_valid=target_valid & predict_mask.unsqueeze(1),
            )

    def _is_self_forced_estimator_warmup_active(self) -> bool:
        """Decide whether the current step is in the estimator-only zone."""
        if self.self_forced_warmup_zone_steps > 0 and self.self_forced_joint_zone_steps > 0:
            return is_self_forced_warmup_zone_step(
                step=int(self._sf_zone_step),
                warmup_zone_steps=int(self.self_forced_warmup_zone_steps),
                joint_zone_steps=int(self.self_forced_joint_zone_steps),
            )
        return False

    def _finish_self_forced_estimator_warmup_step(
        self,
        estimator_loss: Tensor | None,
    ) -> Tensor:
        """Finish the warmup step and return without a generator update."""
        self._clear_self_forced_generator_gradients()
        self._clear_self_forced_backward_context()
        if estimator_loss is None:
            detached_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        else:
            detached_loss = estimator_loss.detach().float()

        self.log(
            "train/loss",
            detached_loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=1,
        )
        self.log(
            "train/self_forced_estimator_warmup/active",
            torch.ones((), device=self.device, dtype=torch.float32),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=1,
        )
        self.log(
            "train/self_forced_estimator_warmup/estimator_loss",
            detached_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=1,
        )
        return detached_loss

    def _is_self_forced_active(self) -> bool:
        """Decide whether to use self-forced NPFM at the current epoch.

        Returns:
            bool: ``True`` when self-forced training is enabled and initialized.
        """
        return bool(
            self.self_forced_enabled
            and self.self_forced_target_teacher is not None
            and self.self_forced_generated_estimator is not None
        )
    def _apply_self_forced_middle_trainable(self) -> None:
        """Apply the fixed middle trainability pattern for self-forcing."""
        if not self.self_forced_enabled:
            return

        apply_self_forced_middle_trainable(self.encoder)
        if self.self_forced_generated_estimator is not None:
            apply_self_forced_middle_trainable(self.self_forced_generated_estimator)
        if self.self_forced_target_teacher is not None:
            self.self_forced_target_teacher.requires_grad_(False)
        if self.self_forced_generator_ema is not None:
            self.self_forced_generator_ema.requires_grad_(False)

    def _set_self_forced_auxiliary_modes(self) -> None:
        """Normalize the default eval/frozen state of the self-forced auxiliary models.

        Returns:
            None
        """
        if self.self_forced_target_teacher is None or self.self_forced_generated_estimator is None:
            return
        self.self_forced_target_teacher.requires_grad_(False)
        self.self_forced_target_teacher.eval()
        self.self_forced_generated_estimator.requires_grad_(True)
        self.self_forced_generated_estimator.eval()
        if self.self_forced_generator_ema is not None:
            self.self_forced_generator_ema.requires_grad_(False)
            self.self_forced_generator_ema.eval()
        self._apply_self_forced_middle_trainable()

    def _copy_online_generator_to_ema(self) -> None:
        """Copy the current online Generator weights directly into the EMA Generator."""
        if self.self_forced_generator_ema is None:
            return
        self.self_forced_generator_ema.load_state_dict(self.encoder.state_dict())
        self.self_forced_generator_ema.requires_grad_(False)
        self.self_forced_generator_ema.eval()

    def _prepare_self_forced_generator_ema(self) -> None:
        """Reconcile the EMA Generator state with the checkpoint situation at fit start."""
        if not self.self_forced_enabled or self.self_forced_generator_ema is None:
            return
        if not self._self_forced_generator_ema_loaded_from_checkpoint:
            self._copy_online_generator_to_ema()
            self.self_forced_generator_update_count.zero_()
            self.self_forced_generator_ema_ready.fill_(False)
            return
        self.self_forced_generator_ema.requires_grad_(False)
        self.self_forced_generator_ema.eval()

    def _is_self_forced_generator_ema_ready(self) -> bool:
        """Check whether the EMA Generator is ready for eval/test use."""
        return bool(
            self.self_forced_enabled
            and self.self_forced_generator_ema is not None
            and hasattr(self, "self_forced_generator_ema_ready")
            and bool(self.self_forced_generator_ema_ready.item())
        )

    def _get_eval_generator(self) -> SMARTFlowDecoder:
        """Return the Generator to use for validation/test."""
        if not bool(getattr(self, "self_forced_use_ema", True)):
            return self.encoder
        if self._is_self_forced_generator_ema_ready():
            return self.self_forced_generator_ema
        return self.encoder

    @torch.no_grad()
    def _update_self_forced_generator_ema_after_step(self) -> None:
        """Update the EMA Generator right after a Generator optimizer step."""
        if not bool(getattr(self, "self_forced_use_ema", True)):
            return
        if not self.self_forced_enabled or self.self_forced_generator_ema is None:
            return
        self.self_forced_generator_update_count.add_(1)
        if int(self.self_forced_generator_update_count.item()) < int(self.self_forced_ema_start_step):
            return
        if not bool(self.self_forced_generator_ema_ready.item()):
            self._copy_online_generator_to_ema()
            self.self_forced_generator_ema_ready.fill_(True)
            return

        ema_weight = float(self.self_forced_ema_weight)
        online_state = self.encoder.state_dict()
        ema_state = self.self_forced_generator_ema.state_dict()
        for name, ema_value in ema_state.items():
            online_value = online_state[name].detach().to(device=ema_value.device)
            if torch.is_floating_point(ema_value):
                ema_value.mul_(ema_weight).add_(
                    online_value.to(dtype=ema_value.dtype),
                    alpha=1.0 - ema_weight,
                )
            else:
                ema_value.copy_(online_value.to(dtype=ema_value.dtype))
        self.self_forced_generator_ema.eval()

    @staticmethod
    def _switch_module_to_eval_preserving_modes(module: nn.Module) -> Dict[nn.Module, bool]:
        """Switch a module to eval mode while keeping autograd, recording the previous modes.

        Args:
            module: Module to switch to eval mode temporarily.

        Returns:
            Dict[nn.Module, bool]: Previous ``training`` flag of each submodule.
        """
        training_modes = {submodule: submodule.training for submodule in module.modules()}
        module.eval()
        return training_modes

    @staticmethod
    def _restore_module_training_modes(training_modes: Dict[nn.Module, bool]) -> None:
        """Restore the saved train/eval mode per submodule.

        Args:
            training_modes: Return value of ``_switch_module_to_eval_preserving_modes``.

        Returns:
            None
        """
        for module, was_training in training_modes.items():
            module.train(was_training)

    def _sync_self_forced_auxiliary_models(self) -> None:
        """Copy Generator weights as the starting point of the frozen teacher and generated estimator.

        Notes:
            Code counterpart of Step 2 and Step 4.1 in the PDF. At training start the
            checkpoint has already been loaded into ``self.encoder``, so those weights
            are used verbatim as the initial weights of ``F_rho`` and ``F_psi``.
            ``F_rho`` stays frozen afterwards, while ``F_psi`` is updated online only
            from generated self-rollouts. However, when resuming from a self-forced
            checkpoint, the ``F_rho`` / ``F_psi`` state inside the checkpoint must be
            preserved, so we skip the re-copy.

        Returns:
            None
        """
        if not self.self_forced_enabled:
            return
        if self.self_forced_target_teacher is None or self.self_forced_generated_estimator is None:
            return
        if self._self_forced_aux_loaded_from_checkpoint:
            self._set_self_forced_auxiliary_modes()
            return
        if not self.self_forced_initialize_aux_on_fit_start:
            return

        encoder_state = self.encoder.state_dict()
        self.self_forced_target_teacher.load_state_dict(encoder_state)
        self.self_forced_generated_estimator.load_state_dict(encoder_state)
        self._set_self_forced_auxiliary_modes()

    @staticmethod
    def _extract_self_forced_generated_estimator_state_dict(
        checkpoint: object,
    ) -> Dict[str, Tensor]:
        """Extract only the generated estimator state from various checkpoint formats."""
        if not isinstance(checkpoint, dict):
            raise TypeError(
                "generated-estimator checkpoint must be a dict saved by torch.save()."
            )
        raw_state = checkpoint.get("state_dict", checkpoint)
        if not isinstance(raw_state, dict):
            raise TypeError("generated-estimator checkpoint state_dict must be a dict.")

        prefix = "self_forced_generated_estimator."
        if any(isinstance(key, str) and key.startswith(prefix) for key in raw_state.keys()):
            return {
                key[len(prefix) :]: value
                for key, value in raw_state.items()
                if isinstance(key, str) and key.startswith(prefix)
            }

        return {
            key: value
            for key, value in raw_state.items()
            if isinstance(key, str) and torch.is_tensor(value)
        }

    def _load_self_forced_generated_estimator(self) -> None:
        """Load an optional pretrained state into the generated estimator."""
        if not self.self_forced_enabled:
            return
        if self.self_forced_generated_estimator is None:
            return
        if not self.self_forced_generated_estimator_init_path:
            return

        init_path = Path(self.self_forced_generated_estimator_init_path)
        if not init_path.is_file():
            raise FileNotFoundError(
                "self_forced.generated_estimator_init_path does not exist: "
                f"{init_path}"
            )

        checkpoint = torch.load(init_path, map_location="cpu", weights_only=False)
        state_dict = self._extract_self_forced_generated_estimator_state_dict(checkpoint)
        self.self_forced_generated_estimator.load_state_dict(
            state_dict,
            strict=True,
        )
        self._set_self_forced_auxiliary_modes()
        print(
            "[self-forced-generated-estimator] loaded generated estimator from "
            f"{init_path}"
        )

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Record whether this is a self-forced resume.

        Args:
            checkpoint: Lightning checkpoint dictionary.

        Returns:
            None
        """
        self._assert_motion_missingness_checkpoint_compatible(checkpoint)
        state_dict = checkpoint.get("state_dict", {})
        has_target_teacher = any(
            key.startswith("self_forced_target_teacher.") for key in state_dict
        )
        has_generated_estimator = any(
            key.startswith("self_forced_generated_estimator.") for key in state_dict
        )
        has_generator_ema = any(
            key.startswith("self_forced_generator_ema.") for key in state_dict
        )
        self._self_forced_aux_loaded_from_checkpoint = bool(
            self.self_forced_enabled and has_target_teacher and has_generated_estimator
        )
        self._self_forced_generator_ema_loaded_from_checkpoint = bool(
            self.self_forced_enabled and has_generator_ema
        )

    def _assert_motion_missingness_checkpoint_compatible(self, checkpoint: Dict[str, Any]) -> None:
        """Explicitly reject old checkpoints that do not match the history/context input structure."""
        state_dict = checkpoint.get("state_dict", {})
        if not isinstance(state_dict, dict):
            return
        current_state = self.state_dict()
        guarded_keys = [
            "encoder.agent_encoder.fine_point_emb.freqs.weight",
            "encoder.agent_encoder.r_a2a_emb.freqs.weight",
        ]
        mismatches: list[str] = []
        removed_history_prefixes = (
            "encoder.agent_encoder.x_a_emb.",
            "encoder.agent_encoder.token_emb_veh.",
            "encoder.agent_encoder.token_emb_ped.",
            "encoder.agent_encoder.token_emb_cyc.",
            "encoder.agent_encoder.fusion_emb.",
        )
        new_history_prefixes = (
            "encoder.agent_encoder.fine_point_emb.",
            "encoder.agent_encoder.fine_pool_key.",
            "encoder.agent_encoder.fine_pool_value.",
            "encoder.agent_encoder.fine_pool_out.",
        )
        has_removed_history = any(
            key.startswith(removed_history_prefixes) for key in state_dict
        )
        has_new_history = any(key.startswith(new_history_prefixes) for key in state_dict)
        if has_removed_history and not has_new_history:
            mismatches.append(
                "checkpoint uses token/coarse motion history embedding, but current "
                "continuous_control expects fine 10Hz history Fourier+pooling embedding"
            )
        for key in guarded_keys:
            checkpoint_value = state_dict.get(key)
            current_value = current_state.get(key)
            if checkpoint_value is None or current_value is None:
                continue
            if tuple(checkpoint_value.shape) != tuple(current_value.shape):
                mismatches.append(
                    f"{key}: checkpoint={tuple(checkpoint_value.shape)}, "
                    f"current={tuple(current_value.shape)}"
                )
        if mismatches:
            raise RuntimeError(
                "Motion Missingness Feature changes flow context input dimensions and "
                "requires a fresh pretrain checkpoint. Incompatible checkpoint tensors: "
                + "; ".join(mismatches)
            )

    def _manual_backward_without_autocast(self, loss: Tensor) -> None:
        """Run only the manual-optimization backward outside of autocast.

        Args:
            loss: Scalar loss to backpropagate.

        Returns:
            None

        Notes:
            Keeps fp32 casting via ``loss.float()``. With ``precision='16-mixed'``,
            Lightning's precision plugin applies ``GradScaler.scale`` inside
            ``manual_backward``, so subsequent steps go through
            ``_clip_and_step_with_optional_scaler`` to keep the
            unscale → clip → step → update order.
        """
        with torch.autocast(device_type=loss.device.type, enabled=False):
            self.manual_backward(loss.float())

    def _get_amp_grad_scaler(self) -> Any | None:
        """Get the GradScaler created by Lightning under fp16 mixed precision.

        Returns:
            Any | None: ``torch.amp.GradScaler`` when ``precision='16-mixed'``,
            otherwise (``bf16-mixed`` / ``32-true``) ``None``.

        Notes:
            Manual optimization does not use Lightning's ``optimizer_step`` path,
            so we must call the scaler's unscale/step/update ourselves.
        """
        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return None
        plugin = getattr(trainer, "precision_plugin", None)
        if plugin is None:
            return None
        return getattr(plugin, "scaler", None)

    def _clip_and_step_with_optional_scaler(
        self,
        optimizer,
        *,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str = "norm",
    ) -> None:
        """Perform an fp16-safe step in unscale → clip → step → update order.

        Args:
            optimizer: Optimizer to step.
            gradient_clip_val: Gradient clip threshold. ``None`` skips clipping.
            gradient_clip_algorithm: Clip algorithm ("norm" or "value").

        Returns:
            None.

        Notes:
            When the ``GradScaler`` is active, ``scaler.unscale_`` restores gradients
            to normal scale before clipping, ``scaler.step`` auto-detects and skips
            inf/NaN, and ``scaler.update`` refreshes the scale factor. Without a
            scaler, the plain path keeps the same semantics.
        """
        scaler = self._get_amp_grad_scaler()
        raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        if scaler is not None:
            scaler.unscale_(raw_optimizer)
        if gradient_clip_val is not None:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=gradient_clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm,
            )
        if scaler is not None:
            scaler.step(raw_optimizer)
            scaler.update()
        else:
            optimizer.step()

    def _clear_self_forced_auxiliary_gradients(self) -> None:
        """Clear gradients of the self-forcing auxiliary models.

        Args:
            None.

        Returns:
            None.

        Notes:
            The target teacher and generated estimator must act only as evaluators in
            the Generator update. Clearing both auxiliary models' gradients at every
            update boundary keeps values from a previous step from leaking into the
            next check.
        """
        if not self.self_forced_enabled:
            return
        clear_module_gradients(self.self_forced_target_teacher)
        clear_module_gradients(self.self_forced_generated_estimator)

    def _clear_self_forced_generator_gradients(self) -> None:
        """Clear gradients of the online Generator.

        Args:
            None.

        Returns:
            None.

        Notes:
            The generated estimator update must train only on detached rollouts, so no
            gradient may remain on the Generator. Generator gradients are cleared after
            the update finishes and right before the estimator backward.
        """
        if not self.self_forced_enabled:
            return
        clear_module_gradients(self.encoder)

    def _prepare_self_forced_generator_backward_boundary(self) -> None:
        """Reset auxiliary model gradients right before the Generator backward.

        Args:
            None.

        Returns:
            None.

        Notes:
            To inspect only the gradients produced by the Generator loss backward, all
            previous gradients of the target teacher and generated estimator are cleared
            right before the backward.
        """
        self._clear_self_forced_auxiliary_gradients()

    def _prepare_self_forced_estimator_backward_boundary(self) -> None:
        """Reset Generator gradients right before the generated estimator backward.

        Args:
            None.

        Returns:
            None.

        Notes:
            To check only whether the estimator loss backward newly created Generator
            gradients, the online Generator and target teacher gradients are cleared
            right before the backward.
        """
        self._clear_self_forced_generator_gradients()
        clear_module_gradients(self.self_forced_target_teacher)

    def _assert_self_forced_generator_update_isolated(self) -> None:
        """Check that the Generator update did not train the auxiliary models.

        Args:
            None.

        Returns:
            None.

        Raises:
            RuntimeError: If the target teacher or generated estimator received gradients.

        Notes:
            The clean-DMD direction must be a fixed target that moves the Generator. A
            failure here means the auxiliary models are being trained inside the
            Generator loss graph.
        """
        if not self.self_forced_enabled:
            return
        assert_no_module_gradients(self.self_forced_target_teacher, "self_forced_target_teacher", "generator update")
        assert_no_module_gradients(self.self_forced_generated_estimator, "self_forced_generated_estimator", "generator update")

    def _assert_self_forced_estimator_update_isolated(self) -> None:
        """Check that the generated estimator update did not train the Generator.

        Args:
            None.

        Returns:
            None.

        Raises:
            RuntimeError: If the online Generator or target teacher received gradients.

        Notes:
            The generated estimator is a model that explains the detached closed-loop
            path produced by the current Generator. Gradients on the Generator from this
            update break the DMD separation principle.
        """
        if not self.self_forced_enabled:
            return
        assert_no_module_gradients(self.encoder, "online Generator", "generated-estimator update")
        assert_no_module_gradients(self.self_forced_target_teacher, "self_forced_target_teacher", "generated-estimator update")

    def _set_token_processor_training_mode(self, is_training: bool) -> None:
        """Safely switch the token processor's train/eval state.

        Args:
            is_training: ``True`` puts it in train mode, ``False`` in eval mode.

        Returns:
            None
        """
        if is_training:
            self.token_processor.train()
        else:
            self.token_processor.eval()

    def _build_eval_features(self, data) -> tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Build eval-mode tokens for self-rollout training.

        Notes:
            Self-forced rollout must use the same agent selection and 0.5-second
            commit/update rules as real inference. So, separately from open-loop anchor
            training, the token processor is briefly switched to eval mode to build the
            evaluation tokens, then restored to its original mode.

        Args:
            data: Training batch.

        Returns:
            tuple[Dict[str, Tensor], Dict[str, Tensor]]: Map tokens and agent-state features.
        """
        was_training = self.token_processor.training
        self._set_token_processor_training_mode(False)
        tokenized_map, agent_features = self.token_processor(data)
        self._set_token_processor_training_mode(was_training)
        return tokenized_map, agent_features

    def _get_self_forced_rollout_steps_2hz(self) -> int:
        """Compute the number of 0.5-second commit blocks matching flow_window_steps.

        Returns:
            int: Number of N-second self-rollout blocks from ``flow_window_steps / 5``.
        """
        if self.flow_window_steps % 5 != 0:
            raise ValueError(
                "self-forced NPFM assumes flow_window_steps is divisible by 5, "
                f"got {self.flow_window_steps}."
            )
        return max(1, int(self.flow_window_steps // 5))

    def _predict_path_flow_clean_estimate(
        self,
        decoder: SMARTFlowDecoder,
        tokenized_map: Dict[str, Tensor],
        agent_features: Dict[str, Tensor],
        noisy_path_norm: Tensor,
        tau: Tensor,
        anchor_mask: Tensor,
    ) -> Dict[str, Tensor]:
        """Compute how the given decoder sees a noisy N-second path as a clean path.

        Args:
            decoder: Decoder acting as ``F_rho`` or ``F_psi``.
            tokenized_map: Eval-mode map token dict.
            agent_features: Eval-mode agent-state feature dict.
            noisy_path_norm: Noisy path of shape ``[n_valid_agent, F_win, 4]``.
            tau: Flow interpolation time of shape ``[n_valid_agent]``.
            anchor_mask: Agent mask for the first anchor, shape ``[n_agent]``.

        Returns:
            Dict[str, Tensor]: Dict containing ``velocity`` and ``clean``.
        """
        map_feature = decoder.encode_map(tokenized_map)
        return decoder.path_flow_velocity_for_anchor0(
            agent_features=agent_features,
            map_feature=map_feature,
            path_noisy_norm=noisy_path_norm,
            tau=tau,
            anchor_mask=anchor_mask,
        )

    def _build_self_forced_zero_metrics(self, reference: Tensor) -> Dict[str, Tensor]:
        """Build the zero metric dict needed for self-forced logging.

        Args:
            reference: Reference tensor to match device and dtype.

        Returns:
            Dict[str, Tensor]: Dict of zero scalars for self-forced losses.
        """
        zero = reference.new_zeros(())
        metric_dict = {
            "sf_loss": zero,
            "gen_estimator_loss": zero,
            "anchor_loss": zero,
            "total_loss": zero,
        }
        return metric_dict

    def _run_self_forced_rollout(
        self,
        tokenized_map: Dict[str, Tensor],
        agent_features: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Build an N-second committed self-rollout with the same rules as real inference.

        Args:
            tokenized_map: Eval-mode map token dict.
            agent_features: Eval-mode agent-state feature dict.

        Returns:
            Dict[str, Tensor]: Closed-loop rollout result. ``pred_traj_10hz`` and
            ``pred_head_10hz`` are the actually committed N-second rollout.
        """
        encoder_modes = self._switch_module_to_eval_preserving_modes(self.encoder)
        try:
            map_feature = self.encoder.encode_map(tokenized_map)
            rollout_cache = self.encoder.prepare_training_rollout_cache(
                agent_features,
                map_feature,
            )
            return self.encoder.training_rollout_from_cache(
                rollout_cache=rollout_cache,
                agent_features=agent_features,
                map_feature=map_feature,
                sampling_scheme=self.self_forced_sampling,
                rollout_steps_2hz=self._get_self_forced_rollout_steps_2hz(),
            )
        finally:
            self._restore_module_training_modes(encoder_modes)

    def _pack_self_forced_committed_rollout(
        self,
        rollout: Dict[str, Tensor],
        agent_features: Dict[str, Tensor],
    ) -> tuple[Tensor, Tensor]:
        """Convert the committed rollout into a packed N-second flow state relative to the anchor origin.

        Args:
            rollout: Output of ``_run_self_forced_rollout``.
            agent_features: Eval-mode agent-state feature dict.

        Returns:
            tuple[Tensor, Tensor]: Packed flow state and agent mask.
                Pose-space shape is ``[n_valid_agent, F_win, 4]``,
                control-space shape is ``[n_valid_agent, F_win, 3]``,
                and mask shape is ``[n_agent]``.

        """
        if "flow_eval_mask" in agent_features:
            anchor_mask = agent_features["flow_eval_mask"][:, 0].bool()
        else:
            anchor_mask = get_anchor0_valid_mask(agent_features)

        committed_path_norm = build_anchor_normalized_committed_path(
            pred_traj_10hz=rollout["pred_traj_10hz"],
            pred_head_10hz=rollout["pred_head_10hz"],
            current_pos=agent_features["ctx_sampled_pos"][:, 1],
            current_head=agent_features["ctx_sampled_heading"][:, 1],
            flow_window_steps=self.flow_window_steps,
        )
        packed_path_norm = committed_path_norm[anchor_mask]
        packed_path_norm = build_packed_normalized_committed_control(
            committed_path_norm=packed_path_norm,
            agent_type=agent_features["type"][anchor_mask].to(device=packed_path_norm.device),
            agent_length=(
                agent_features["shape"][:, 0][anchor_mask].to(device=packed_path_norm.device)
                if "shape" in agent_features
                else None
            ),
            pos_scale_m=self.encoder.agent_encoder.control_pos_scale_m,
            vehicle_yaw_scale_rad=self.encoder.agent_encoder.control_vehicle_yaw_scale_rad,
            pedestrian_yaw_scale_rad=self.encoder.agent_encoder.control_pedestrian_yaw_scale_rad,
            cyclist_yaw_scale_rad=self.encoder.agent_encoder.control_cyclist_yaw_scale_rad,
            vehicle_no_slip_point_ratio=self.encoder.agent_encoder.control_vehicle_no_slip_point_ratio,
            cyclist_no_slip_point_ratio=self.encoder.agent_encoder.control_cyclist_no_slip_point_ratio,
        )
        return packed_path_norm, anchor_mask

    def _update_generated_path_flow_estimator(
        self,
        tokenized_map: Dict[str, Tensor],
        agent_features: Dict[str, Tensor],
        committed_path_norm: Tensor,
        anchor_mask: Tensor,
        *,
        has_committed_path_global: bool | None = None,
    ) -> Tensor:
        """Update the generated estimator F_psi online with detached self-rollouts.

        Args:
            tokenized_map: Eval-mode map token dict.
            agent_features: Eval-mode agent-state feature dict.
            committed_path_norm: N-second self-forced flow state the Generator actually
                executed. Shape is ``[n_valid_agent, F_win, 4]`` in pose-space and
                ``[n_valid_agent, F_win, 3]`` in control-space.
            anchor_mask: Agent mask for the first anchor.
                Shape is ``[n_agent]``.
            has_committed_path_global: Whether any self-forced path exists across all
                DDP ranks. If not provided, it is synchronized inside this function.

        Returns:
            Tensor: Flow matching loss of the last estimator update.

        """
        if self.self_forced_generated_estimator is None:
            raise RuntimeError("self_forced_generated_estimator is not initialized.")
        if self.self_forced_target_teacher is None:
            raise RuntimeError("self_forced_target_teacher is not initialized.")

        optimizer = self.optimizers()[1]
        last_loss = committed_path_norm.new_zeros(())
        has_committed_path_local = committed_path_norm.numel() > 0
        if has_committed_path_global is None:
            has_committed_path_global = self._sync_distributed_bool_any(
                has_committed_path_local,
                device=committed_path_norm.device,
            )
        if not has_committed_path_global:
            return last_loss.detach()

        clean_path = committed_path_norm.detach().clone()
        estimator_tokenized_map = detach_tensor_tree(tokenized_map)
        estimator_agent_features = detach_tensor_tree(agent_features)
        estimator_anchor_mask = anchor_mask.detach()

        self.toggle_optimizer(optimizer)
        self.self_forced_target_teacher.eval()
        self.self_forced_generated_estimator.train()
        try:
            with module_gradients_disabled(self.encoder, self.self_forced_target_teacher):
                optimizer.zero_grad(set_to_none=True)
                self._prepare_self_forced_estimator_backward_boundary()
                if has_committed_path_local:
                    with torch.no_grad():
                        flow_sample = self.self_forced_generated_estimator.agent_encoder.flow_ode.sample(
                            clean_path,
                            target_type="velocity",
                        )
                    noisy_path_norm = flow_sample.x_t.detach()
                    tau = flow_sample.tau.detach()
                    flow_target = flow_sample.target.detach()
                    pred_dict = self._predict_path_flow_clean_estimate(
                        decoder=self.self_forced_generated_estimator,
                        tokenized_map=estimator_tokenized_map,
                        agent_features=estimator_agent_features,
                        noisy_path_norm=noisy_path_norm,
                        tau=tau,
                        anchor_mask=estimator_anchor_mask,
                    )
                    last_loss = flow_matching_loss(pred_dict["velocity"], flow_target)
                else:
                    last_loss = self._build_trainable_connected_zero_loss(
                        self.self_forced_generated_estimator,
                    )
                self._manual_backward_without_autocast(last_loss)
                self._assert_self_forced_estimator_update_isolated()
                self._clip_and_step_with_optional_scaler(
                    optimizer,
                    gradient_clip_val=self.self_forced_gradient_clip_val,
                    gradient_clip_algorithm="norm",
                )
                self._clear_self_forced_auxiliary_gradients()
                self._clear_self_forced_generator_gradients()
        finally:
            self._clear_self_forced_auxiliary_gradients()
            self._clear_self_forced_generator_gradients()
            self.untoggle_optimizer(optimizer)
            self._set_self_forced_auxiliary_modes()
        return last_loss.detach()

    def _compute_self_forced_direction(
        self,
        tokenized_map: Dict[str, Tensor],
        agent_features: Dict[str, Tensor],
        committed_path_norm: Tensor,
        anchor_mask: Tensor,
        active_control_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute the clean-DMD direction from fixed evaluator outputs.

        Args:
            tokenized_map: Map token dict.
            agent_features: Agent-state feature dict.
            committed_path_norm: Self-forced control state the Generator actually
                executed closed-loop. Shape is
                ``[n_valid_agent, flow_window_steps, 3]``.
            anchor_mask: Agent mask valid relative to the first anchor.
                Shape is ``[n_agent]``.
            active_control_mask: Active axis mask used for DMD. Shape is
                ``[n_valid_agent, 1, flow_dim]``.
        Returns:
            Tensor: Normalized DMD direction to add to the current committed path.
            Same shape as ``committed_path_norm``.

        Notes:
            In the Generator update, the target teacher and generated estimator are not
            training targets. Both models are used only as evaluators that see the same
            noisy path and emit clean path estimates. Hence all auxiliary model calls
            are wrapped in ``no_grad`` and the final direction is detached.
        """
        if self.self_forced_target_teacher is None or self.self_forced_generated_estimator is None:
            raise RuntimeError("self-forced auxiliary models are not initialized.")

        self.self_forced_target_teacher.eval()
        self.self_forced_generated_estimator.eval()
        self._clear_self_forced_auxiliary_gradients()
        with torch.no_grad():
            clean_for_guidance = committed_path_norm.detach()
            flow_sample = self.encoder.agent_encoder.flow_ode.sample(
                clean_for_guidance,
                target_type="velocity",
                tau_low=0.02,
                tau_high=0.98,
            )
            target_pred = self._predict_path_flow_clean_estimate(
                decoder=self.self_forced_target_teacher,
                tokenized_map=tokenized_map,
                agent_features=agent_features,
                noisy_path_norm=flow_sample.x_t,
                tau=flow_sample.tau,
                anchor_mask=anchor_mask,
            )
            generated_pred = self._predict_path_flow_clean_estimate(
                decoder=self.self_forced_generated_estimator,
                tokenized_map=tokenized_map,
                agent_features=agent_features,
                noisy_path_norm=flow_sample.x_t,
                tau=flow_sample.tau,
                anchor_mask=anchor_mask,
            )
            path_delta = build_clean_dmd_direction(
                committed_path_norm=clean_for_guidance,
                target_clean_norm=target_pred["clean"],
                generated_clean_norm=generated_pred["clean"],
                noisy_path_norm=flow_sample.x_t,
                tau=flow_sample.tau,
                active_mask=active_control_mask,
                normalizer_eps=self.self_forced_direction_normalizer_eps,
                entropy_beta=self.self_forced_entropy_beta,
            )

        self._assert_self_forced_generator_update_isolated()
        return path_delta.to(dtype=committed_path_norm.dtype).detach()

    def _build_self_forced_active_control_mask(
        self,
        agent_features: Dict[str, Tensor],
        committed_path_norm: Tensor,
        anchor_mask: Tensor,
    ) -> Tensor:
        """Build a mask so self-forced DMD only acts on actuatable control axes."""
        if anchor_mask.ndim != 1:
            raise ValueError(
                f"anchor_mask must have shape [n_agent], "
                f"got {tuple(anchor_mask.shape)}."
            )
        if "type" not in agent_features:
            raise KeyError("agent_features must contain type for self-forced active-control DMD.")
        agent_type = agent_features["type"][anchor_mask].to(
            device=committed_path_norm.device
        )
        if agent_type.shape[0] != committed_path_norm.shape[0]:
            raise ValueError(
                "anchor_mask selected agent count must match committed_path_norm batch: "
                f"got {agent_type.shape[0]} and {committed_path_norm.shape[0]}."
            )
        return build_active_control_mask(
            agent_type=agent_type,
            flow_dim=int(committed_path_norm.shape[-1]),
            device=committed_path_norm.device,
            dtype=committed_path_norm.dtype,
        )


    def _compute_self_forced_distribution_matching_loss(
        self,
        tokenized_map: Dict[str, Tensor],
        agent_features: Dict[str, Tensor],
        committed_path_norm: Tensor,
        anchor_mask: Tensor,
    ) -> Tensor:
        """Compute the DMD generator loss.

        Args:
            tokenized_map: Eval-mode map token dict.
            agent_features: Eval-mode agent-state feature dict.
            committed_path_norm: Self-forced flow state actually executed by the generator.
                ``[n_valid_agent, flow_window_steps, 4]`` in pose-space,
                ``[n_valid_agent, flow_window_steps, 3]`` in control-space.
            anchor_mask: Agent mask used at the first anchor.
                Shape is ``[n_agent]``.

        Returns:
            Tensor: Scalar distribution matching loss. Shape is ``[]``.
        """
        active_control_mask = self._build_self_forced_active_control_mask(
            agent_features=agent_features,
            committed_path_norm=committed_path_norm,
            anchor_mask=anchor_mask,
        )
        dmd_step_scale = float(self.self_forced_path_step_size)
        path_delta = self._compute_self_forced_direction(
            tokenized_map=tokenized_map,
            agent_features=agent_features,
            committed_path_norm=committed_path_norm,
            anchor_mask=anchor_mask,
            active_control_mask=active_control_mask,
        )
        sf_loss, target_path_norm = active_control_dmd_surrogate_loss(
            committed_path_norm=committed_path_norm,
            dmd_direction=path_delta,
            active_mask=active_control_mask,
            dmd_injection_scale=dmd_step_scale,
        )
        self._set_self_forced_backward_context(
            committed_path_norm=committed_path_norm,
            path_delta=path_delta,
            target_path_norm=target_path_norm,
            active_control_mask=active_control_mask,
            dmd_injection_scale=committed_path_norm.new_tensor(dmd_step_scale),
        )
        return sf_loss

    def on_fit_start(self) -> None:
        """Enable the fast closed-loop validation mode before training starts.

        Lightning calls ``on_fit_start`` before the sanity check.
        So reducing the validation batch count here makes both the pre-training
        sanity check and in-training validation use the same fast rule.

        Returns:
            None
        """
        self._configure_fast_wosac_validation_scope()
        self._apply_fit_time_validation_batch_limit()
        self._sync_self_forced_auxiliary_models()
        self._load_self_forced_generated_estimator()
        self._prepare_self_forced_generator_ema()

    def on_validation_start(self) -> None:
        """Retry the automatic scorer batch-count adjustment right before validation starts."""
        self._configure_fast_wosac_validation_scope()

    def setup(self, stage: str) -> None:
        """Pre-adjust the validation dataloader cap so it is not smaller than the scorer scene count."""
        if stage in {"fit", "validate"}:
            self._configure_fast_wosac_validation_scope()

    def on_fit_end(self) -> None:
        """Clean up the temporarily modified validation limit values after training ends.

        Returns:
            None
        """
        self._restore_fit_time_validation_batch_limit()

    @staticmethod
    def _summarize_nonfinite_tensor(tensor: Tensor) -> str:
        """Build a summary string for a non-finite tensor."""
        detached = tensor.detach()
        finite_mask = torch.isfinite(detached)
        nonfinite_count = int((~finite_mask).sum().item())
        finite_abs_max = float(detached[finite_mask].abs().max().item()) if finite_mask.any() else float("nan")
        return (
            f"shape={tuple(detached.shape)}, dtype={detached.dtype}, "
            f"nonfinite_count={nonfinite_count}, finite_abs_max={finite_abs_max}"
        )

    def _set_self_forced_backward_context(self, **tensors: Tensor) -> None:
        """Store SF tensors for error-only diagnostics without scanning them."""
        self._self_forced_backward_context = {
            name: tensor.detach() for name, tensor in tensors.items()
        }

    def _clear_self_forced_backward_context(self) -> None:
        self._self_forced_backward_context = None

    def _format_self_forced_backward_context(self) -> str:
        if not self._self_forced_backward_context:
            return ""
        summaries = [
            f"{name}=({self._summarize_nonfinite_tensor(tensor)})"
            for name, tensor in self._self_forced_backward_context.items()
        ]
        return " Self-forced backward context: " + "; ".join(summaries)

    def _training_step_manual_open_loop(self, data, batch_idx):
        """Train the existing open-loop loss with the manual optimizer in epochs before self-forced starts.

        Args:
            data: Training scene batch.
            batch_idx: Current batch index.

        Returns:
            Tensor: Detached total loss for logging.
        """
        tokenized_map, agent_features = self.token_processor(data)
        pred = self.encoder(
            tokenized_map,
            agent_features,
            anchor_mask_key="flow_train_mask",
        )
        fm_loss, open_metric_dict, sample_count, has_open_loop_targets = self._open_loop_denoise_metrics(
            pred,
            zero_loss_module=self.encoder,
        )
        total_loss = fm_loss
        self._accumulate_open_loop_train_epoch_metrics(
            total_loss=total_loss,
            fm_loss=fm_loss,
            open_metric_dict=open_metric_dict,
            sample_count=sample_count,
        )
        has_open_loop_targets_pending = self._start_distributed_bool_any(
            has_open_loop_targets,
            device=total_loss.device,
        )

        generator_optimizer = self.optimizers()[0]
        self.toggle_optimizer(generator_optimizer)
        try:
            generator_optimizer.zero_grad(set_to_none=True)
            self._prepare_self_forced_generator_backward_boundary()
            self._manual_backward_without_autocast(total_loss)
            self._assert_self_forced_generator_update_isolated()
            has_open_loop_targets_global = self._finish_distributed_bool_any(
                has_open_loop_targets_pending
            )
            if has_open_loop_targets_global:
                self._clip_and_step_with_optional_scaler(
                    generator_optimizer,
                    gradient_clip_val=self.self_forced_gradient_clip_val,
                    gradient_clip_algorithm="norm",
                )
                self._update_self_forced_generator_ema_after_step()
        finally:
            self._clear_self_forced_generator_gradients()
            self.untoggle_optimizer(generator_optimizer)

        return total_loss.detach()

    def _training_step_self_forced(self, data, batch_idx):
        """Self-forced NPFM training step corresponding to PDF Steps 3-10.

        Args:
            data: Training scene batch.
            batch_idx: Current batch index.

        Returns:
            Tensor: Detached total loss for logging.
        """
        self._sf_zone_step = int(self._sf_zone_step) + 1
        self.log(
            "train/sf/entropy_beta",
            torch.tensor(self.self_forced_entropy_beta, device=self.device, dtype=torch.float32),
            on_step=True,
            on_epoch=False,
            sync_dist=False,
            batch_size=1,
        )
        warmup_active = self._is_self_forced_estimator_warmup_active()
        if self.self_forced_warmup_zone_steps > 0 and self.self_forced_joint_zone_steps > 0:
            self.log(
                "train/sf_zone/warmup_active",
                torch.tensor(1.0 if warmup_active else 0.0, device=self.device),
                on_step=True,
                on_epoch=False,
                sync_dist=False,
                batch_size=1,
            )
        tokenized_map_eval, agent_features_eval = self._build_eval_features(data)
        is_generator_step = (not warmup_active) and (
            (int(batch_idx) + 1) % int(self.self_forced_cadence) == 0
        )
        if warmup_active or not is_generator_step:
            with torch.no_grad():
                rollout = self._run_self_forced_rollout(
                    tokenized_map_eval,
                    agent_features_eval,
                )
        else:
            rollout = self._run_self_forced_rollout(
                tokenized_map_eval,
                agent_features_eval,
            )
        committed_path_norm, anchor_mask = self._pack_self_forced_committed_rollout(
            rollout=rollout,
            agent_features=agent_features_eval,
        )
        has_committed_path_local = committed_path_norm.numel() > 0
        has_committed_path_global = self._sync_distributed_bool_any(
            has_committed_path_local,
            device=committed_path_norm.device,
        )
        if not has_committed_path_global:
            if warmup_active:
                return self._finish_self_forced_estimator_warmup_step(None)
            if not is_generator_step:
                detached_loss = committed_path_norm.new_zeros(()).detach()
                self.log("train/loss", detached_loss, on_step=True, on_epoch=True, sync_dist=True, batch_size=1)
                self.log(
                    "train/sf_is_generator_step",
                    0.0,
                    on_step=True,
                    on_epoch=False,
                    sync_dist=True,
                    batch_size=1,
                )
                return detached_loss
            zero_loss = self._build_trainable_connected_zero_loss(self.encoder)
            generator_optimizer = self.optimizers()[0]
            self.toggle_optimizer(generator_optimizer)
            try:
                generator_optimizer.zero_grad(set_to_none=True)
                self._prepare_self_forced_generator_backward_boundary()
                self._manual_backward_without_autocast(zero_loss)
                self._assert_self_forced_generator_update_isolated()
            finally:
                self._clear_self_forced_generator_gradients()
                self.untoggle_optimizer(generator_optimizer)
            self.log("train/loss", zero_loss.detach(), on_step=True, on_epoch=True, sync_dist=True, batch_size=1)
            return zero_loss.detach()

        gen_estimator_loss = self._update_generated_path_flow_estimator(
            tokenized_map=tokenized_map_eval,
            agent_features=agent_features_eval,
            committed_path_norm=committed_path_norm,
            anchor_mask=anchor_mask,
            has_committed_path_global=has_committed_path_global,
        )
        if warmup_active:
            return self._finish_self_forced_estimator_warmup_step(gen_estimator_loss)
        if not is_generator_step:
            self._clear_self_forced_generator_gradients()
            self._clear_self_forced_backward_context()
            self.log(
                "train/sf_generated_estimator_loss",
                gen_estimator_loss,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=1,
            )
            self.log(
                "train/sf_is_generator_step",
                0.0,
                on_step=True,
                on_epoch=False,
                sync_dist=True,
                batch_size=1,
            )
            return gen_estimator_loss.detach()
        if has_committed_path_local:
            sf_loss = self._compute_self_forced_distribution_matching_loss(
                tokenized_map=tokenized_map_eval,
                agent_features=agent_features_eval,
                committed_path_norm=committed_path_norm,
                anchor_mask=anchor_mask,
            )
        else:
            sf_loss = self._build_trainable_connected_zero_loss(self.encoder)
        total_loss = sf_loss
        if not torch.isfinite(total_loss):
            context = self._format_self_forced_backward_context()
            self._clear_self_forced_backward_context()
            raise RuntimeError(
                "Non-finite self-forced total_loss detected: "
                f"{self._summarize_nonfinite_tensor(total_loss)}"
                f"{context}"
            )

        generator_optimizer = self.optimizers()[0]
        try:
            self.toggle_optimizer(generator_optimizer)
            try:
                generator_optimizer.zero_grad(set_to_none=True)
                self._prepare_self_forced_generator_backward_boundary()
                self._manual_backward_without_autocast(total_loss)
                self._assert_self_forced_generator_update_isolated()
                self._clip_and_step_with_optional_scaler(
                    generator_optimizer,
                    gradient_clip_val=self.self_forced_gradient_clip_val,
                    gradient_clip_algorithm="norm",
                )
                self._update_self_forced_generator_ema_after_step()
                self._clear_self_forced_generator_gradients()
            finally:
                self.untoggle_optimizer(generator_optimizer)
        finally:
            self._clear_self_forced_backward_context()

        self.log("train/loss", total_loss.detach(), on_step=True, on_epoch=True, sync_dist=True, batch_size=1)
        self.log("train/sf_npfm_loss", sf_loss.detach(), on_step=False, on_epoch=True, sync_dist=True, batch_size=1)
        self.log("train/sf_is_generator_step", 1.0, on_step=True, on_epoch=False, sync_dist=True, batch_size=1)
        self.log("train/sf_generated_estimator_loss", gen_estimator_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=1)
        return total_loss.detach()

    def training_step(self, data, batch_idx):
        """Compute the Flow Matching loss for one batch.

        Args:
            data: Training scene batch.
            batch_idx: Current batch index.

        Returns:
            Tensor: Final training loss.
        """
        if self.self_forced_enabled:
            if self._is_self_forced_active():
                return self._training_step_self_forced(data=data, batch_idx=batch_idx)
            return self._training_step_manual_open_loop(data=data, batch_idx=batch_idx)
        tokenized_map, agent_features = self.token_processor(data)
        """ pred
flow_pred_norm [n_valid_anchor, 20, 4]
flow_target_norm [n_valid_anchor, 20, 4]
    -> compare flow_pred_norm / flow_target_norm to compute the FM loss
flow_pred_clean_norm [n_valid_anchor, 20, 4] -> velocity prediction recovered into clean trajectory space
flow_clean_norm [n_valid_anchor, 20, 4]
    -> ground-truth trajectory (compare flow_pred_clean_norm / flow_clean_norm to compute ADE/FDE/yaw error)
        """
        pred = self.encoder(
            tokenized_map,
            agent_features,
            anchor_mask_key="flow_train_mask",
        )
        """
fm_loss: 
    Tensor shape []
open_metric_dict: 
    Dict[str, Tensor]
        """
        fm_loss, open_metric_dict, sample_count, has_open_loop_targets = self._open_loop_denoise_metrics(
            pred,
            zero_loss_module=self,
        )
        total_loss = fm_loss
        if not torch.isfinite(fm_loss):
            raise RuntimeError(f"Non-finite fm_loss detected: {self._summarize_nonfinite_tensor(fm_loss)}")
        if not torch.isfinite(total_loss):
            raise RuntimeError(
                "Non-finite total_loss detected: "
                f"{self._summarize_nonfinite_tensor(total_loss)}"
            )

        self._accumulate_open_loop_train_epoch_metrics(
            total_loss=total_loss,
            fm_loss=fm_loss,
            open_metric_dict=open_metric_dict,
            sample_count=sample_count,
        )
        self._record_automatic_open_loop_targets(
            has_open_loop_targets=has_open_loop_targets,
            loss=total_loss,
        )
        return total_loss

    def _record_automatic_open_loop_targets(
        self,
        *,
        has_open_loop_targets: bool,
        loss: Tensor,
    ) -> None:
        """Record automatic-optimization target coverage across all DDP ranks."""

        has_open_loop_targets_pending = self._start_distributed_bool_any(
            has_open_loop_targets,
            device=loss.device,
        )
        self._automatic_open_loop_has_target_pending.append(has_open_loop_targets_pending)

    def on_before_optimizer_step(self, optimizer) -> None:
        """Block updates for automatic optimization steps that have no targets across all of DDP."""
        if not bool(getattr(self, "automatic_optimization", True)):
            return
        has_open_loop_targets_global = bool(self._automatic_open_loop_has_target_since_step)
        if self._automatic_open_loop_has_target_pending:
            has_open_loop_targets_global = any(
                self._finish_distributed_bool_any(pending)
                for pending in self._automatic_open_loop_has_target_pending
            )
            self._automatic_open_loop_has_target_pending.clear()
        self._skip_next_automatic_optimizer_step = not has_open_loop_targets_global
        if not has_open_loop_targets_global:
            optimizer.zero_grad(set_to_none=True)
        self._automatic_open_loop_has_target_since_step = False
        self._skip_next_automatic_optimizer_step = False

    def on_after_backward(self) -> None:
        """Do not run an extra gradient scan after backward.

        Keep the loss/parameter non-finite fail-fast on the forward path, and drop
        the debug-only check that iterated all gradients every step to reduce
        pretrain step latency.
        """
        return

    def validation_step(self, data, batch_idx):
        eval_generator = self._get_eval_generator()
        tokenized_map, agent_features = self.token_processor(data)
        map_feature = eval_generator.encode_map(tokenized_map)

        if self.val_open_loop:
            denoise_pred = eval_generator.forward_from_map_feature(
                map_feature=map_feature,
                agent_features=agent_features,
                anchor_mask_key="flow_eval_mask",
            )
            open_sample_count = int(denoise_pred["flow_clean_norm"].shape[0])
            open_pred_clean_norm = eval_generator.sample_open_loop_future(
                anchor_hidden=denoise_pred["anchor_hidden"],
                anchor_mask=denoise_pred["anchor_mask"],
                sampling_scheme=self.rollout_sampling,
                sampling_seed=self._get_validation_batch_seed(batch_idx),
            )
            open_pred_metric_norm = eval_generator.flow_norm_to_pose_metric_norm(
                value=open_pred_clean_norm,
                agent_type=denoise_pred.get("flow_metric_agent_type"),
                agent_length=denoise_pred.get("flow_metric_agent_length"),
            )
            open_target_metric_norm = denoise_pred.get(
                "flow_clean_metric_norm",
                denoise_pred["flow_clean_norm"],
            )
            open_metric_dict = self._build_open_loop_metric_dict(
                pred_clean_norm=open_pred_metric_norm,
                target_clean_norm=open_target_metric_norm,
            )
            self._update_weighted_validation_metrics(
                metric_store=self.val_open_epoch_metrics,
                metric_dict=open_metric_dict,
                sample_count=open_sample_count,
            )

        return_flow_2s_preview = batch_idx < self.n_vis_batch
        pred_traj, pred_z, pred_head, flow_preview = self._run_closed_loop_rollouts(
            rollout_encoder=eval_generator,
            data=data,
            agent_features=agent_features,
            map_feature=map_feature,
            return_flow_2s_preview=return_flow_2s_preview,
        )
        scenario_rollouts = None
        vehicle_validity = None
        if self.sim_agents_submission.is_active:
            self.sim_agents_submission.update(
                scenario_id=data["scenario_id"],
                **_rollout_kwargs(data, pred_traj, pred_z, pred_head),
            )
            scenario_rollouts = self.sim_agents_submission.aggregate_current_batch()
        else:
            scenario_rollouts = self._update_closed_loop_metric_states(
                data=data,
                batch_idx=batch_idx,
                pred_traj=pred_traj,
                pred_z=pred_z,
                pred_head=pred_head,
            )
            vehicle_validity = self._last_vehicle_validity

        update_wosac_distribution_metric_from_model(
            model=self,
            data=data,
            pred_traj=pred_traj,
            **(vehicle_validity or {}),
        )

        if self.global_rank == 0 and batch_idx < self.n_vis_batch and scenario_rollouts is not None:
            video_logger = self._get_video_logger()
            agent_id = data["agent"]["id"]
            agent_batch = data["agent"]["batch"]
            for scen_idx in range(self.n_vis_scenario):
                video_paths = render_evaluation_video(
                    scenario_path=data["tfrecord_path"][scen_idx],
                    save_dir=self.video_dir / f"batch_{batch_idx:02d}-scenario_{scen_idx:02d}",
                    scenario_rollout=scenario_rollouts[scen_idx],
                    n_vis_rollout=self.n_vis_rollout,
                    vis_ghost_gt=self.vis_ghost_gt,
                    flow_preview=self._get_scenario_flow_preview(
                        agent_id=agent_id,
                        agent_batch=agent_batch,
                        scenario_index=scen_idx,
                        flow_preview=flow_preview,
                    ),
                    flow_preview_commit_steps=self.encoder.agent_encoder.shift,
                )
                for video_path in video_paths:
                    if video_logger is not None:
                        video_logger.log_video("/".join(video_path.split("/")[-3:]), [video_path])

    @property
    def _logged_epoch(self) -> int:
        """Epoch number written next to epoch-level metrics.

        ``log_epoch`` wins once it has been set (it starts at -1); the trainer's
        own counter is the fallback.
        """
        if self.log_epoch >= 0:
            return self.log_epoch
        return self.current_epoch

    def on_validation_epoch_end(self):
        log_and_reset_wosac_distribution_metric(
            model=self,
            metric=self.wosac_distribution_metrics,
        )
        if self.val_open_loop:
            epoch_open_metrics = self._compute_and_reset_validation_metrics(
                prefix="val_open",
                metric_store=self.val_open_epoch_metrics,
            )
            for metric_name, metric_value in epoch_open_metrics.items():
                self.log(metric_name, metric_value, on_step=False, on_epoch=True, sync_dist=True)

        if not self.sim_agents_submission.is_active:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                reduced_metric_state = self.sim_agents_metrics.get_state_tensor(device=self.device)
                torch.distributed.all_reduce(reduced_metric_state)
                epoch_sim_agents_metrics = self.sim_agents_metrics.compute_from_state_tensor(
                    reduced_metric_state
                )
                minade_value: Tensor | None = None
                if self._should_compute_closed_loop_minade():
                    reduced_minade_state = torch.stack(
                        [
                            self.minADE.sum.detach().to(device=self.device),
                            self.minADE.count.detach().to(device=self.device),
                        ]
                    )
                    torch.distributed.all_reduce(reduced_minade_state)
                    minade_value = reduced_minade_state[0] / reduced_minade_state[1].clamp_min(1e-6)
            else:
                epoch_sim_agents_metrics = self.sim_agents_metrics.compute()
                minade_value = None
                if self._should_compute_closed_loop_minade():
                    minade_value = self.minADE.compute()
                    if self.minADE_predict.count > 0:
                        minade_predict_value = self.minADE_predict.compute()
                        epoch_sim_agents_metrics[
                            "val_closed/sim_agents_2025/minADE_tracks_to_predict"
                        ] = minade_predict_value
            closed_loop_metric = epoch_sim_agents_metrics[self.closed_loop_metric_name]
            if self.scorer_scene_num > 0:
                expected_scene_count = self.scorer_scene_num
                actual_scene_count = int(
                    epoch_sim_agents_metrics[
                        "val_closed/sim_agents_2025/scenario_counter"
                    ]
                    .detach()
                    .cpu()
                    .item()
                )
                if actual_scene_count != expected_scene_count:
                    raise RuntimeError(
                        f"scorer_scene_num={expected_scene_count} requires exactly that "
                        "many closed-loop scorer scenes, "
                        f"but evaluated {actual_scene_count}. Adjust "
                        "world_size, val_batch_size, limit_val_batches, or "
                        "scorer_scene_num so they match exactly."
                    )
            if self.global_rank == 0 and minade_value is not None:
                epoch_sim_agents_metrics[self.val_closed_minade_name] = minade_value
            self.log(
                self.closed_loop_metric_name,
                closed_loop_metric,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )
            if self.global_rank == 0 and self.logger is not None:
                epoch_sim_agents_metrics["epoch"] = self._logged_epoch
                self.logger.log_metrics(epoch_sim_agents_metrics)
            self.sim_agents_metrics.reset()
            self.minADE.reset()
            self.minADE_predict.reset()
        if self.sim_agents_submission.is_active:
            self.sim_agents_submission.save_sub_file()

    def configure_optimizers(self):
        lr_total_epochs = int(self.trainer.max_epochs)

        def lr_lambda(_scheduler_step: int) -> float:
            # Paced by the epoch counter, not by the step index the scheduler passes in.
            return warmup_cosine_ratio(
                step=self.current_epoch + 1,
                warmup_steps=self.lr_warmup_steps,
                total_steps=lr_total_epochs,
                min_ratio=self.lr_min_ratio,
            )

        if self.self_forced_enabled:
            self._apply_self_forced_middle_trainable()
            generator_params = [param for param in self.encoder.parameters() if param.requires_grad]
            if not generator_params:
                raise RuntimeError("No trainable generator parameters found for self-forced optimization.")
            self_forced_betas = (0.0, 0.999)
            generator_optimizer = torch.optim.Adam(
                generator_params,
                lr=self.lr,
                betas=self_forced_betas,
            )
            if self.self_forced_generated_estimator is None:
                raise RuntimeError("self_forced_generated_estimator is not initialized.")
            estimator_params = [
                param for param in self.self_forced_generated_estimator.parameters() if param.requires_grad
            ]
            if not estimator_params:
                raise RuntimeError("No trainable generated-estimator parameters found.")
            generated_estimator_optimizer = torch.optim.Adam(
                estimator_params,
                lr=self.self_forced_estimator_lr,
                betas=self_forced_betas,
            )
            return [generator_optimizer, generated_estimator_optimizer]

        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return [optimizer], [lr_scheduler]

    def on_train_epoch_start(self) -> None:
        """Reset the open-loop train metric accumulator for the new epoch."""
        self._reset_open_loop_train_epoch_metrics()
        self._automatic_open_loop_has_target_pending.clear()

    def on_train_epoch_end(self) -> None:
        """Step the scheduler once per epoch if present under self-forced manual optimization.

        Returns:
            None
        """
        self._log_open_loop_train_epoch_metrics()
        if not self.self_forced_enabled:
            return
        schedulers = self.lr_schedulers()
        if schedulers is None:
            return
        if isinstance(schedulers, (list, tuple)):
            if len(schedulers) == 0:
                return
            scheduler = schedulers[0]
        else:
            scheduler = schedulers
        scheduler.step()

    def test_step(self, data, batch_idx):
        eval_generator = self._get_eval_generator()
        tokenized_map, agent_features = self.token_processor(data)
        map_feature = eval_generator.encode_map(tokenized_map)
        pred_traj, pred_z, pred_head, _ = self._run_closed_loop_rollouts(
            rollout_encoder=eval_generator,
            data=data,
            agent_features=agent_features,
            map_feature=map_feature,
        )
        update_wosac_distribution_metric_from_model(
            model=self,
            data=data,
            pred_traj=pred_traj,
        )

        self.sim_agents_submission.update(
            scenario_id=data["scenario_id"],
            **_rollout_kwargs(data, pred_traj, pred_z, pred_head),
        )
        self.sim_agents_submission.aggregate_current_batch()

    def on_test_epoch_end(self):
        log_and_reset_wosac_distribution_metric(
            model=self,
            metric=self.test_wosac_distribution_metrics,
        )
        self.sim_agents_submission.save_sub_file()
