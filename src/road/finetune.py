# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from omegaconf import DictConfig

from src.data.target_builder import WaymoTargetBuilderVal
from src.road.cache import build_selected_epoch_cache
from src.road.generator import RoadGenerationConfig, generate_road_epoch_cache
from src.logging.ranked import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


@dataclass(frozen=True)
class RoadRuntimeConfig:
    """Paths and generation settings needed while running RoaD fine-tuning."""

    source_train_raw_dir: Path
    work_dir: Path
    selected_variant_seed: int
    cleanup_used_cache: bool
    generation: RoadGenerationConfig


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    """Read a value the same way from a DictConfig or a plain object.

    Args:
        cfg: Config object to read from.
        key: Name to read.
        default: Default used when the value is missing.

    Returns:
        Any: Config value or the default.
    """
    if cfg is None:
        return default
    if isinstance(cfg, DictConfig):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_road_runtime_config(cfg: DictConfig) -> RoadRuntimeConfig:
    """Extract only the RoaD runtime settings from the Hydra config.

    Args:
        cfg: Full Hydra config.

    Returns:
        RoadRuntimeConfig: Settings needed for RoaD cache generation and cleanup.
    """
    road_cfg = cfg.get("road")
    if not road_cfg or not bool(road_cfg.get("enabled", False)):
        raise ValueError("RoaD fine-tuning requires road.enabled=true.")

    generation = RoadGenerationConfig(
        candidates_per_agent=int(road_cfg.get("candidates_per_agent", 64)),
        rollouts_per_scenario=int(road_cfg.get("rollouts_per_scenario", 3)),
        rollout_steps=int(road_cfg.get("rollout_steps", 80)),
        commit_steps=int(road_cfg.get("commit_steps", 5)),
        selection_horizon_steps=int(road_cfg.get("selection_horizon_steps", 20)),
        temperature=float(road_cfg.get("temperature", 0.8)),
        generation_batch_size=int(road_cfg.get("generation_batch_size", 1)),
        candidate_micro_batch_size=int(road_cfg.get("candidate_micro_batch_size", 4)),
        seed=int(cfg.get("seed", 817)),
        source_count_hint=int(road_cfg.get("num_source_scenarios", 486_995)),
        overwrite_cache=bool(road_cfg.get("overwrite_cache", False)),
    )
    if generation.rollouts_per_scenario != 3:
        raise ValueError(
            "This RoaD implementation is configured for the requested default of "
            f"3 rollouts per scenario, got {generation.rollouts_per_scenario}."
        )
    if generation.candidates_per_agent != 64:
        raise ValueError(
            "This RoaD implementation follows the requested K=64 candidate setting, "
            f"got {generation.candidates_per_agent}."
        )
    if generation.rollout_steps != 80 or generation.commit_steps != 5:
        raise ValueError(
            "RoaD WOSAC setting must use 80 future steps and 5-step commits, "
            f"got rollout_steps={generation.rollout_steps}, commit_steps={generation.commit_steps}."
        )

    if generation.selection_horizon_steps != 20:
        raise ValueError(
            "RoaD WOSAC candidate selection must use 20 steps, "
            f"got {generation.selection_horizon_steps}."
        )
    if abs(float(generation.temperature) - 0.8) > 1.0e-6:
        raise ValueError(
            "RoaD sampling temperature must be 0.8, "
            f"got {generation.temperature}."
        )

    return RoadRuntimeConfig(
        source_train_raw_dir=Path(str(road_cfg.get("source_train_raw_dir"))),
        work_dir=Path(str(road_cfg.get("work_dir"))),
        selected_variant_seed=int(road_cfg.get("selected_variant_seed", int(cfg.get("seed", 817)))),
        cleanup_used_cache=bool(road_cfg.get("cleanup_used_cache", True)),
        generation=generation,
    )


def _barrier(trainer: Trainer) -> None:
    """Synchronize file creation order across distributed-training processes.

    Args:
        trainer: Lightning trainer.

    Returns:
        None
    """
    strategy = getattr(trainer, "strategy", None)
    if strategy is not None and hasattr(strategy, "barrier"):
        strategy.barrier("road-cache-sync")


def _trainer_rank_world(trainer: Trainer) -> tuple[int, int]:
    """Get rank and world size from the Lightning trainer.

    Args:
        trainer: Lightning trainer.

    Returns:
        tuple[int, int]: ``(rank, world_size)``.
    """
    rank = int(getattr(trainer, "global_rank", 0) or 0)
    world_size = int(getattr(trainer, "world_size", 1) or 1)
    return rank, max(1, world_size)


def _model_device(model: LightningModule) -> torch.device:
    """Get the device the model parameters live on.

    Args:
        model: Lightning model that will generate the RoaD data.

    Returns:
        torch.device: Model device.
    """
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RoadEpochCacheManager:
    """Creates and deletes the always-refresh RoaD cache on a per-epoch basis."""

    def __init__(self, runtime_config: RoadRuntimeConfig) -> None:
        """Initialize the RoaD cache manager.

        Args:
            runtime_config: RoaD paths and generation settings.
        """
        self.runtime_config = runtime_config
        self.transform = WaymoTargetBuilderVal()

    def epoch_dir(self, epoch_idx: int) -> Path:
        """Build the RoaD cache root path for a given epoch.

        Args:
            epoch_idx: Epoch index, starting at 0.

        Returns:
            Path: Path of the form ``epoch_xxx``.
        """
        return self.runtime_config.work_dir / f"epoch_{int(epoch_idx):03d}"

    def selected_dir(self, epoch_idx: int) -> Path:
        """Build the selected cache path the training loader actually reads for a given epoch.

        Args:
            epoch_idx: Epoch index, starting at 0.

        Returns:
            Path: Selected cache folder path.
        """
        return self.epoch_dir(epoch_idx) / "selected"

    def variant_dirs(self, epoch_idx: int) -> list[Path]:
        """Build the list of rollout variant folders for a given epoch.

        Args:
            epoch_idx: Epoch index, starting at 0.

        Returns:
            list[Path]: Paths from ``variant_00`` through ``variant_02``.
        """
        return [
            self.epoch_dir(epoch_idx) / "all" / f"variant_{variant_idx:02d}"
            for variant_idx in range(self.runtime_config.generation.rollouts_per_scenario)
        ]

    def prepare_epoch(
        self,
        model: LightningModule,
        datamodule: LightningDataModule,
        trainer: Trainer,
        epoch_idx: int,
    ) -> Path:
        """Build one epoch's RoaD cache with the current model and swap the train dataset.

        Args:
            model: Current Flow Matching model.
            datamodule: Training datamodule.
            trainer: Lightning trainer.
            epoch_idx: Epoch index to prepare, starting at 0.

        Returns:
            Path: Selected cache folder the datamodule will read.
        """
        rank, world_size = _trainer_rank_world(trainer)
        epoch_dir = self.epoch_dir(epoch_idx)
        selected_dir = self.selected_dir(epoch_idx)
        epoch_dir.mkdir(parents=True, exist_ok=True)

        if getattr(trainer, "is_global_zero", rank == 0):
            log.info(
                "Preparing RoaD epoch cache: "
                f"epoch={epoch_idx}, source={self.runtime_config.source_train_raw_dir}, "
                f"work_dir={epoch_dir}, N={self.runtime_config.generation.source_count_hint}, "
                f"generated_per_epoch={self.runtime_config.generation.source_count_hint * 3}"
            )

        was_training = bool(model.training)
        model.eval()
        generated = generate_road_epoch_cache(
            model=model,
            source_train_raw_dir=self.runtime_config.source_train_raw_dir,
            epoch_dir=epoch_dir,
            transform=self.transform,
            config=self.runtime_config.generation,
            epoch_idx=epoch_idx,
            device=_model_device(model),
            rank=rank,
            world_size=world_size,
        )
        if was_training:
            model.train()
        _barrier(trainer)

        selected_dir.mkdir(parents=True, exist_ok=True)
        selected = build_selected_epoch_cache(
            variant_dirs=self.variant_dirs(epoch_idx),
            selected_dir=selected_dir,
            epoch_idx=epoch_idx,
            seed=self.runtime_config.selected_variant_seed,
            rank=rank,
            world_size=world_size,
        )
        _barrier(trainer)

        if not hasattr(datamodule, "refresh_train_dataset"):
            raise AttributeError(
                "RoaD fine-tuning requires MultiDataModule.refresh_train_dataset(). "
                "Apply the RoaD datamodule patch first."
            )
        datamodule.refresh_train_dataset(selected_dir.as_posix())
        if getattr(trainer, "is_global_zero", rank == 0):
            log.info(
                "RoaD epoch cache is ready: "
                f"epoch={epoch_idx}, generated_by_rank={generated}, selected_by_rank={selected}, "
                f"train_raw_dir={selected_dir}"
            )
        return selected_dir

    def cleanup_epoch(self, trainer: Trainer, epoch_idx: int) -> None:
        """Delete a RoaD epoch cache that has already been used for training.

        Args:
            trainer: Lightning trainer.
            epoch_idx: Epoch index to delete, starting at 0.

        Returns:
            None
        """
        if not self.runtime_config.cleanup_used_cache:
            return
        _barrier(trainer)
        rank, _ = _trainer_rank_world(trainer)
        if getattr(trainer, "is_global_zero", rank == 0):
            shutil.rmtree(self.epoch_dir(epoch_idx), ignore_errors=True)
            log.info(f"Deleted used RoaD cache: epoch={epoch_idx}, dir={self.epoch_dir(epoch_idx)}")
        _barrier(trainer)


class RoadAlwaysRefreshCallback(Callback):
    """Callback that rebuilds the next epoch's RoaD cache after every epoch ends."""

    def __init__(self, manager: RoadEpochCacheManager) -> None:
        """Initialize the callback.

        Args:
            manager: Manager for epoch cache creation/deletion.
        """
        super().__init__()
        self.manager = manager
        self._initial_epoch_prepared = False

    def on_fit_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        """Build the epoch-0 RoaD cache right before training starts.

        Args:
            trainer: Lightning trainer.
            pl_module: Model about to be trained.

        Returns:
            None
        """
        if self._initial_epoch_prepared:
            return
        datamodule = trainer.datamodule
        if datamodule is None:
            raise RuntimeError("RoaD callback requires trainer.datamodule.")
        self.manager.prepare_epoch(
            model=pl_module,
            datamodule=datamodule,
            trainer=trainer,
            epoch_idx=0,
        )
        self._initial_epoch_prepared = True

    def on_train_epoch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        """After each training epoch, build the next epoch's cache and delete the current one.

        Args:
            trainer: Lightning trainer.
            pl_module: Model currently being trained.

        Returns:
            None
        """
        datamodule = trainer.datamodule
        if datamodule is None:
            raise RuntimeError("RoaD callback requires trainer.datamodule.")
        current_epoch = int(trainer.current_epoch)
        next_epoch = current_epoch + 1
        max_epochs = int(trainer.max_epochs or 0)
        if next_epoch < max_epochs and not bool(getattr(trainer, "should_stop", False)):
            self.manager.prepare_epoch(
                model=pl_module,
                datamodule=datamodule,
                trainer=trainer,
                epoch_idx=next_epoch,
            )
        self.manager.cleanup_epoch(trainer=trainer, epoch_idx=current_epoch)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Clean up the last epoch's cache once training fully ends.

        Args:
            trainer: Lightning trainer.
            pl_module: Current model.

        Returns:
            None
        """
        if trainer.current_epoch is None:
            return
        self.manager.cleanup_epoch(trainer=trainer, epoch_idx=int(trainer.current_epoch))


def run_road_finetune(
    cfg: DictConfig,
    datamodule: LightningDataModule,
    model: LightningModule,
    trainer: Trainer,
) -> None:
    """Run RoaD fine-tuning as a standalone action.

    Args:
        cfg: Full Hydra config.
        datamodule: Existing WOMD cache datamodule.
        model: Flow Matching model loaded with pretrained checkpoint weights.
        trainer: Lightning trainer.

    Returns:
        None
    """
    runtime_config = build_road_runtime_config(cfg)
    manager = RoadEpochCacheManager(runtime_config)
    callback = RoadAlwaysRefreshCallback(manager)
    trainer.callbacks.append(callback)

    reload_frequency = int(getattr(trainer, "reload_dataloaders_every_n_epochs", 0) or 0)
    if reload_frequency != 1:
        raise ValueError(
            "RoaD fine-tuning requires trainer.reload_dataloaders_every_n_epochs=1 "
            "so each epoch reads the newly selected cache."
        )

    log.info("Starting independent RoaD fine-tuning!")
    trainer.fit(model=model, datamodule=datamodule)
