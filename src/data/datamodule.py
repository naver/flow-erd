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
"""Serve the preprocessed WOMD scenarios to training and evaluation.

This module owns two decisions and delegates everything else. It decides which
cached splits a given run has to open, and which transforms are attached to
them. How samples are spread across GPUs, how batches are balanced by memory,
and how they are collated are each answered by their own module, which this one
only wires together.

Sidecar payloads are the exception that needs code here. Flow training targets
are precomputed and stored beside the cache, and reading them inside the
dataloader workers is what keeps that file IO off the training step; the
transform and collater below are what make that possible.
"""

import hashlib
from pathlib import Path
from typing import Optional

import torch
from lightning import LightningDataModule
from lightning.pytorch.utilities.types import EVAL_DATALOADERS, TRAIN_DATALOADERS
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import BaseTransform

from src.data.dataset import MultiDataset

from .exact_distributed_sampler import ExactDistributedSampler
from .memory_balanced_batch_sampler import (
    MemoryBalancedDistributedBatchSampler,
    load_memory_metadata,
    memory_balance_weights,
)
from .target_builder import WaymoTargetBuilderVal


FLOW_TARGET_SIDECAR_ROW_ORDER_ANCHOR_MAJOR = "anchor_major_v1"


def _checked_sample_fraction(train_epoch_sample_fraction: float) -> float:
    """Reject an epoch fraction that would sample nothing, or more than exists."""

    fraction = float(train_epoch_sample_fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(
            "train_epoch_sample_fraction must be in (0, 1], "
            f"got {train_epoch_sample_fraction}."
        )
    return fraction


class SequentialTransform(BaseTransform):
    def __init__(self, *transforms: BaseTransform) -> None:
        super().__init__()
        self.transforms = tuple(
            transform for transform in transforms if transform is not None
        )

    def forward(self, data):
        for transform in self.transforms:
            data = transform(data)
        return data


class FlowTargetSidecarPayloadTransform(BaseTransform):
    """Load precomputed Flow training targets in DataLoader workers.

    The model-side token processor still owns validation and collation. This
    transform only moves deterministic sidecar file IO out of the training step
    so worker prefetch can overlap it with GPU compute.
    """

    def __init__(self, sidecar_root: str) -> None:
        super().__init__()
        self.sidecar_root = Path(sidecar_root)

    def _sidecar_path(self, scenario_id: str) -> Path:
        safe_hash = hashlib.sha1(str(scenario_id).encode("utf-8")).hexdigest()
        return self.sidecar_root / f"{safe_hash}.pt"

    @staticmethod
    def _scenario_id_from_data(data) -> str:
        scenario_id = getattr(data, "scenario_id", None)
        if scenario_id is None and isinstance(data, dict):
            scenario_id = data.get("scenario_id")
        if isinstance(scenario_id, (list, tuple)):
            if len(scenario_id) != 1:
                raise ValueError(f"Expected one scenario id, got {scenario_id!r}")
            scenario_id = scenario_id[0]
        if scenario_id is None:
            raise KeyError("Sample does not contain scenario_id.")
        return str(scenario_id)

    def forward(self, data):
        scenario_id = self._scenario_id_from_data(data)
        path = self._sidecar_path(scenario_id)
        if not path.exists():
            raise FileNotFoundError(f"Missing flow target sidecar: {path}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        metadata = payload.get("metadata", {})
        if str(metadata.get("scenario_id")) != scenario_id:
            raise ValueError(
                f"Flow target sidecar scenario mismatch: expected={scenario_id}, "
                f"actual={metadata.get('scenario_id')}"
            )
        data.flow_target_sidecar_payload = payload
        return data


class FlowTargetSidecarCollater:
    """Collate sidecar payload rows into the order consumed by FlowTokenProcessor."""

    legacy_cache_keys = (
        "control_aligned_future_heading",
        "control_aligned_future_pos",
        "control_alignment_cache_key",
        "control_transition_norm_future",
    )
    map_keys = ("token_idx",)
    per_agent_keys = ("flow_train_mask",)
    row_keys = (
        "flow_train_clean_norm",
        "flow_train_clean_metric_norm",
        "flow_train_loss_mask",
    )

    def __call__(self, data_list):
        payloads = [
            getattr(data, "flow_target_sidecar_payload", None) for data in data_list
        ]
        if any(payload is None for payload in payloads):
            raise RuntimeError(
                "Missing flow target sidecar payload during batch collation."
            )

        batch = Batch.from_data_list(
            data_list,
            exclude_keys=["flow_target_sidecar_payload", *self.legacy_cache_keys],
        )
        batch.flow_target_sidecar_payload = self._collate_payloads(payloads)
        return batch

    @staticmethod
    def _metadata_list(payloads, key: str) -> list:
        return [payload.get("metadata", {}).get(key) for payload in payloads]

    @staticmethod
    def _cat_present(
        payloads, section: str, keys: tuple[str, ...]
    ) -> dict[str, torch.Tensor]:
        values: dict[str, torch.Tensor] = {}
        for key in keys:
            if all(key in payload[section] for payload in payloads):
                values[key] = torch.cat(
                    [payload[section][key] for payload in payloads], dim=0
                )
        return values

    @staticmethod
    def _split_flow_rows(agent_payload: dict, key: str) -> list[torch.Tensor]:
        counts = agent_payload["flow_train_mask"].long().sum(dim=0).tolist()
        value = agent_payload[key]
        chunks: list[torch.Tensor] = []
        cursor = 0
        for count in counts:
            next_cursor = cursor + int(count)
            chunks.append(value[cursor:next_cursor])
            cursor = next_cursor
        if cursor != int(value.shape[0]):
            raise ValueError(
                f"Flow target sidecar row count mismatch for {key}: "
                f"mask_count={cursor}, value_rows={int(value.shape[0])}."
            )
        return chunks

    def _collate_agent_rows(self, payloads) -> dict[str, torch.Tensor]:
        agent_payloads = [payload["agent"] for payload in payloads]
        collated = self._cat_present(payloads, "agent", self.per_agent_keys)
        if not agent_payloads:
            return collated
        num_anchor = int(agent_payloads[0]["flow_train_mask"].shape[1])
        for key in self.row_keys:
            if not all(key in item for item in agent_payloads):
                continue
            split_rows = [
                self._split_flow_rows(agent_payload, key)
                for agent_payload in agent_payloads
            ]
            ordered_parts: list[torch.Tensor] = []
            for anchor_idx in range(num_anchor):
                for sample_idx in range(len(agent_payloads)):
                    part = split_rows[sample_idx][anchor_idx]
                    if int(part.shape[0]) > 0:
                        ordered_parts.append(part)
            if ordered_parts:
                collated[key] = torch.cat(ordered_parts, dim=0).contiguous()
            else:
                example = agent_payloads[0][key]
                collated[key] = example.new_zeros((0,) + tuple(example.shape[1:]))
        return collated

    def _collate_payloads(self, payloads) -> dict:
        return {
            "metadata": {
                "version": 2,
                "scenario_id": self._metadata_list(payloads, "scenario_id"),
                "fingerprint": self._metadata_list(payloads, "fingerprint"),
                "flow_row_order": FLOW_TARGET_SIDECAR_ROW_ORDER_ANCHOR_MAJOR,
            },
            "map": self._cat_present(payloads, "map", self.map_keys),
            "agent": self._collate_agent_rows(payloads),
        }


class MultiDataModule(LightningDataModule):
    """Open the cached splits a run needs and hand them to the right loaders."""

    # Which splits each stage actually reads. Opening the others would scan
    # tens of thousands of cached scenarios that the run never looks at.
    _SPLITS_PER_STAGE = {
        "fit": ("train", "val"),
        "validate": ("val",),
        "test": ("test",),
    }

    def __init__(
        self,
        train_batch_size: int,
        val_batch_size: int,
        test_batch_size: int,
        cache_root: str,
        shuffle: bool,
        num_workers: int,
        prefetch_factor: Optional[int],
        pin_memory: bool,
        persistent_workers: bool,
        train_include_validation: bool = False,
        train_epoch_sample_fraction: float = 1.0,
    ) -> None:
        super().__init__()

        # How much of an epoch to draw, from where, and in what order.
        self.train_epoch_sample_fraction = _checked_sample_fraction(
            train_epoch_sample_fraction
        )
        self.train_include_validation = bool(train_include_validation)
        self.shuffle = shuffle

        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.test_batch_size = test_batch_size

        # Prefetching and persistence describe worker processes, so they are
        # meaningless, and in torch an outright error, when there are none.
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor if num_workers > 0 else None
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers and num_workers > 0

        # One root for every split, so a run cannot silently mix two
        # preprocessing generations.
        cache_root_path = Path(cache_root)
        self.train_raw_dir = str(cache_root_path / "training")
        self.val_raw_dir = str(cache_root_path / "validation")
        self.test_raw_dir = str(cache_root_path / "testing")
        self.val_tfrecords_splitted = str(
            cache_root_path / "validation_tfrecords_splitted"
        )

        self._flow_sidecar_root = ""

        self.train_target_transform = WaymoTargetBuilderVal()
        self.train_transform = self._build_train_transform()
        self.val_transform = WaymoTargetBuilderVal()
        self.test_transform = WaymoTargetBuilderVal()

    def _build_train_transform(self) -> BaseTransform:
        if self._flow_sidecar_root:
            return SequentialTransform(
                self.train_target_transform,
                FlowTargetSidecarPayloadTransform(
                    sidecar_root=self._flow_sidecar_root,
                ),
            )
        return self.train_target_transform

    def configure_train_flow_target_sidecar(
        self,
        sidecar_root: str,
    ) -> None:
        """Enable DataLoader-worker sidecar preload with a resolved fingerprint root."""

        resolved_root = str(sidecar_root)
        if not resolved_root:
            raise ValueError("Flow target sidecar root must not be empty.")
        if self._flow_sidecar_root == resolved_root:
            return
        self._flow_sidecar_root = resolved_root
        self.train_transform = self._build_train_transform()
        if hasattr(self, "train_dataset"):
            self.refresh_train_dataset()

    def refresh_train_dataset(self, train_raw_dir: Optional[str] = None) -> None:
        """Rebuilds the train dataset after switching the training cache folder.

        Args:
            train_raw_dir: New training cache folder to read. If omitted, the
                current ``self.train_raw_dir`` is kept.

        Returns:
            None
        """
        if train_raw_dir is not None:
            self.train_raw_dir = str(train_raw_dir)
        train_dirs = [self.train_raw_dir]
        if self.train_include_validation:
            train_dirs.append(self.val_raw_dir)
        self.train_dataset = MultiDataset(train_dirs, self.train_transform)

    def _open_validation_split(self) -> MultiDataset:
        """Validation carries the split scenario files the WOSAC metric reads.

        Testing does not: nothing is scored locally there, so the protos are
        never opened and asking for them would only cost a directory scan.
        """

        return MultiDataset(
            self.val_raw_dir,
            self.val_transform,
            tfrecord_dir=self.val_tfrecords_splitted,
        )

    def setup(self, stage: Optional[str] = None) -> None:
        """Open the splits this stage reads.

        Lightning passes no stage at all when the caller did not name one,
        which for this module means fitting.
        """

        splits = self._SPLITS_PER_STAGE.get("fit" if stage is None else stage)
        if splits is None:
            raise ValueError(
                f"stage must be one of fit, validate or test, got {stage!r}."
            )
        if "train" in splits:
            self.refresh_train_dataset()
        if "val" in splits:
            self.val_dataset = self._open_validation_split()
        if "test" in splits:
            self.test_dataset = MultiDataset(self.test_raw_dir, self.test_transform)

    def _get_trainer_world_info(self) -> tuple[int, int]:
        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return 1, 0
        world_size = int(getattr(trainer, "world_size", 1) or 1)
        global_rank = int(getattr(trainer, "global_rank", 0) or 0)
        return max(1, world_size), global_rank

    def _build_memory_balanced_batch_sampler(self):
        world_size, global_rank = self._get_trainer_world_info()
        metadata = load_memory_metadata(self.train_dataset.raw_paths)
        sample_weight = memory_balance_weights(metadata)
        return MemoryBalancedDistributedBatchSampler(
            sample_weight=sample_weight,
            batch_size=self.train_batch_size,
            num_replicas=world_size,
            rank=global_rank,
            shuffle=self.shuffle,
            fraction=self.train_epoch_sample_fraction,
        )

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        if not hasattr(self, "train_dataset"):
            self.refresh_train_dataset()
        if not self._flow_sidecar_root:
            raise RuntimeError(
                "Flow target sidecars must be configured before training."
            )

        base_loader_kwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
        }
        if self.prefetch_factor is not None:
            base_loader_kwargs["prefetch_factor"] = self.prefetch_factor

        batch_sampler = self._build_memory_balanced_batch_sampler()
        return TorchDataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=FlowTargetSidecarCollater(),
            **base_loader_kwargs,
        )

    def _build_eval_sampler(self, dataset):
        world_size, global_rank = self._get_trainer_world_info()
        if world_size <= 1:
            return None

        return ExactDistributedSampler(
            dataset=dataset,
            num_replicas=world_size,
            rank=global_rank,
            shuffle=False,
        )

    def val_dataloader(self) -> EVAL_DATALOADERS:
        sampler = self._build_eval_sampler(self.val_dataset)
        loader_kwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
            "drop_last": False,
        }
        if self.prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = self.prefetch_factor

        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            sampler=sampler,
            **loader_kwargs,
        )

    def test_dataloader(self) -> EVAL_DATALOADERS:
        sampler = self._build_eval_sampler(self.test_dataset)
        loader_kwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
            "drop_last": False,
        }
        if self.prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = self.prefetch_factor

        return DataLoader(
            self.test_dataset,
            batch_size=self.test_batch_size,
            shuffle=False,
            sampler=sampler,
            **loader_kwargs,
        )
