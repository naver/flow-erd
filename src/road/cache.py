# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import hashlib
import os
import pickle
import shutil
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import torch
from torch import Tensor


def clone_sample_to_cpu(value: Any) -> Any:
    """Safely copy tensors to CPU values before caching.

    Args:
        value: Value going into the pickle cache. May contain tensors, dicts, lists, and tuples.

    Returns:
        Any: Same structure as the input, with every tensor ``detach().cpu().clone()``-ed.
    """
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, MutableMapping):
        return {k: clone_sample_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_sample_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_sample_to_cpu(v) for v in value)
    return value


def safe_scenario_id(sample: Mapping[str, Any], source_path: Path) -> str:
    """Fetch the source scenario id reliably.

    Args:
        sample: Scenario dict read from the source `.pkl`.
        source_path: Source file path used as a fallback when the scenario id is missing.

    Returns:
        str: Scenario id string.
    """
    scenario_id = sample.get("scenario_id")
    if scenario_id is None or str(scenario_id) == "":
        return source_path.stem
    return str(scenario_id)


def estimate_future_velocity(
    future_xy: Tensor,
    future_valid: Tensor,
    history_last_xy: Tensor,
    dt: float = 0.1,
) -> Tensor:
    """Recompute 10Hz velocity from RoaD future positions.

    Args:
        future_xy: RoaD future centers. Shape is ``[n_agent, 80, 2]``.
        future_valid: RoaD future validity. Shape is ``[n_agent, 80]``.
        history_last_xy: Last history center. Shape is ``[n_agent, 2]``.
        dt: Time step. Defaults to 0.1s for WOMD 10Hz.

    Returns:
        Tensor: Future velocity. Shape is ``[n_agent, 80, 2]``.
    """
    if future_xy.dim() != 3 or future_xy.shape[-1] != 2:
        raise ValueError(f"future_xy must have shape [N,80,2], got {tuple(future_xy.shape)}.")
    if future_valid.shape != future_xy.shape[:2]:
        raise ValueError(
            "future_valid shape must match future_xy first two dims: "
            f"future_valid={tuple(future_valid.shape)}, future_xy={tuple(future_xy.shape)}."
        )
    prev_xy = torch.cat([history_last_xy.unsqueeze(1), future_xy[:, :-1]], dim=1)
    velocity = (future_xy - prev_xy) / float(dt)
    velocity = velocity.masked_fill(~future_valid.bool().unsqueeze(-1), 0.0)
    return velocity


def build_road_cache_sample(
    source_sample: Mapping[str, Any],
    rollout_xy: Tensor,
    rollout_heading: Tensor,
    rollout_valid: Tensor,
    rollout_index: int,
    source_path: Path,
) -> dict[str, Any]:
    """Build a RoaD cache sample with the same schema as the source WOMD cache.

    Args:
        source_sample: Source `.pkl` sample.
        rollout_xy: Selected RoaD future centers. Shape is ``[n_agent, 80, 2]``.
        rollout_heading: Selected RoaD future headings. Shape is ``[n_agent, 80]``.
        rollout_valid: Selected RoaD future validity. Shape is ``[n_agent, 80]``.
        rollout_index: Index of this RoaD rollout within the same scenario.
        source_path: Source `.pkl` path.

    Returns:
        dict[str, Any]: RoaD `.pkl` sample directly readable by the existing training pipeline.
    """
    road_sample = clone_sample_to_cpu(source_sample)
    agent = road_sample["agent"]
    scenario_id = safe_scenario_id(source_sample, source_path)

    position = agent["position"].clone()
    heading = agent["heading"].clone()
    velocity = agent["velocity"].clone()
    valid_mask = agent["valid_mask"].clone()

    rollout_xy = rollout_xy.detach().cpu().to(dtype=position.dtype)
    rollout_heading = rollout_heading.detach().cpu().to(dtype=heading.dtype)
    rollout_valid = rollout_valid.detach().cpu().bool()

    n_agent = int(position.shape[0])
    if tuple(rollout_xy.shape) != (n_agent, 80, 2):
        raise ValueError(
            "rollout_xy must have shape [n_agent,80,2], "
            f"expected={(n_agent, 80, 2)}, actual={tuple(rollout_xy.shape)}."
        )
    if tuple(rollout_heading.shape) != (n_agent, 80):
        raise ValueError(
            "rollout_heading must have shape [n_agent,80], "
            f"expected={(n_agent, 80)}, actual={tuple(rollout_heading.shape)}."
        )

    original_future_valid = valid_mask[:, 11:91].bool()
    # RoaD replaces only future positions and headings. The valid mask and z values keep the source WOMD cache.
    future_valid = original_future_valid

    position[:, 11:91, :2] = rollout_xy
    heading[:, 11:91] = rollout_heading
    velocity[:, 11:91] = estimate_future_velocity(
        future_xy=rollout_xy,
        future_valid=future_valid,
        history_last_xy=position[:, 10, :2],
    )
    valid_mask[:, 11:91] = future_valid

    agent["position"] = position
    agent["heading"] = heading
    agent["velocity"] = velocity
    agent["valid_mask"] = valid_mask
    road_sample["agent"] = agent
    road_sample["scenario_id"] = f"{scenario_id}__road_r{int(rollout_index):02d}"
    road_sample["source_scenario_id"] = scenario_id
    road_sample["road_rollout_index"] = int(rollout_index)
    road_sample["road_source_path"] = source_path.as_posix()
    return road_sample


def write_pickle(sample: Mapping[str, Any], output_path: Path) -> None:
    """Save a sample as a pickle file.

    Args:
        sample: Sample dict to save.
        output_path: Target `.pkl` path.

    Returns:
        None
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        pickle.dump(sample, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, output_path)


def choose_variant_for_epoch(
    scenario_id: str,
    epoch_idx: int,
    num_variants: int,
    seed: int,
) -> int:
    """Uniformly pick one of the 3 rollouts for each epoch.

    Args:
        scenario_id: Source scenario id.
        epoch_idx: Current RoaD fine-tuning epoch index, starting at 0.
        num_variants: Number of RoaD rollouts per scenario.
        seed: Base seed for reproducibility.

    Returns:
        int: Selected rollout index.
    """
    if num_variants <= 0:
        raise ValueError(f"num_variants must be positive, got {num_variants}.")
    key = f"{seed}:{epoch_idx}:{scenario_id}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="little", signed=False)
    return value % int(num_variants)


def link_or_copy_variant(source_path: Path, target_path: Path) -> None:
    """Hardlink the selected RoaD cache, falling back to a copy on failure.

    Args:
        source_path: Actual RoaD variant cache file.
        target_path: File path the training loader reads this epoch.

    Returns:
        None
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        target_path.unlink()
    try:
        os.link(source_path, target_path)
    except OSError:
        shutil.copy2(source_path, target_path)


def build_selected_epoch_cache(
    variant_dirs: Sequence[Path],
    selected_dir: Path,
    epoch_idx: int,
    seed: int,
    rank: int,
    world_size: int,
) -> int:
    """Pick one cache per scenario from the generated 3N and build the training folder.

    Args:
        variant_dirs: Cache folders, one per rollout index.
        selected_dir: Folder the training loader actually reads this epoch.
        epoch_idx: Current RoaD epoch index, starting at 0.
        seed: Seed for selection reproducibility.
        rank: Current distributed-training process rank.
        world_size: Total number of processes.

    Returns:
        int: Number of selected cache files created by this rank.
    """
    if len(variant_dirs) == 0:
        raise ValueError("variant_dirs must not be empty.")
    for variant_dir in variant_dirs:
        if not variant_dir.exists():
            raise FileNotFoundError(f"RoaD variant directory does not exist: {variant_dir}")

    selected_dir.mkdir(parents=True, exist_ok=True)
    base_paths = sorted(p for p in variant_dirs[0].glob("*") if p.is_file())
    rank = int(rank)
    world_size = max(1, int(world_size))
    made = 0
    for source0 in base_paths[rank::world_size]:
        scenario_id = source0.stem
        variant_idx = choose_variant_for_epoch(
            scenario_id=scenario_id,
            epoch_idx=epoch_idx,
            num_variants=len(variant_dirs),
            seed=seed,
        )
        source_path = variant_dirs[variant_idx] / source0.name
        if not source_path.exists():
            raise FileNotFoundError(f"Selected RoaD variant is missing: {source_path}")
        target_path = selected_dir / source0.name
        link_or_copy_variant(source_path, target_path)
        made += 1
    return made
