# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

import pytest
import torch

from src.data.memory_balanced_batch_sampler import (
    MemoryBalancedDistributedBatchSampler,
)


def _epoch_batch_indices(sampler, epoch: int) -> list[int]:
    sampler.set_epoch(epoch)
    return [index for batch in sampler for index in batch]


def test_fraction_rejects_non_integral_reciprocal() -> None:
    with pytest.raises(ValueError, match="1 / train_epoch_sample_fraction"):
        MemoryBalancedDistributedBatchSampler(
            sample_weight=torch.arange(10, dtype=torch.float64),
            batch_size=2,
            fraction=0.3,
            num_replicas=1,
            rank=0,
            shuffle=True,
        )


def test_memory_balanced_partition_mode_covers_full_dataset_before_balancing() -> None:
    sampler = MemoryBalancedDistributedBatchSampler(
        sample_weight=torch.arange(12, dtype=torch.float64),
        batch_size=3,
        num_replicas=1,
        rank=0,
        shuffle=True,
        seed=23,
        fraction=0.25,
    )

    epoch_sets = [set(_epoch_batch_indices(sampler, epoch)) for epoch in range(4)]

    assert set.union(*epoch_sets) == set(range(12))
    for left in range(4):
        for right in range(left + 1, 4):
            assert epoch_sets[left].isdisjoint(epoch_sets[right])


def test_memory_balanced_partition_mode_shards_same_global_cycle_across_ranks() -> None:
    samplers = [
        MemoryBalancedDistributedBatchSampler(
            sample_weight=torch.arange(12, dtype=torch.float64),
            batch_size=2,
            num_replicas=2,
            rank=rank,
            shuffle=True,
            seed=29,
            fraction=0.25,
        )
        for rank in range(2)
    ]

    epoch_sets = []
    for epoch in range(4):
        combined = set()
        for sampler in samplers:
            combined.update(_epoch_batch_indices(sampler, epoch))
        epoch_sets.append(combined)

    assert set.union(*epoch_sets) == set(range(12))
    for left in range(4):
        for right in range(left + 1, 4):
            assert epoch_sets[left].isdisjoint(epoch_sets[right])
