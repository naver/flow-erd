# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import copy
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from torch import Tensor
from torch_geometric.data import Batch

from src.road.cache import build_road_cache_sample, safe_scenario_id, write_pickle
from src.road.geometry import corner_distance_score, wrap_angle


@dataclass(frozen=True)
class RoadGenerationConfig:
    """Config holding only the values needed for RoaD cache generation."""

    candidates_per_agent: int = 64
    rollouts_per_scenario: int = 3
    rollout_steps: int = 80
    commit_steps: int = 5
    selection_horizon_steps: int = 20
    temperature: float = 0.8
    generation_batch_size: int = 1
    candidate_micro_batch_size: int = 4
    seed: int = 817
    source_count_hint: int = 486_995
    overwrite_cache: bool = False


def build_sampling_scheme(config: RoadGenerationConfig) -> SimpleNamespace:
    """Build the RoaD sampling config passed to the Flow decoder.

    Args:
        config: RoaD generation config.

    Returns:
        SimpleNamespace: Object with the rollout noise scale.
    """
    return SimpleNamespace(
        noise_scale=float(config.temperature),
        temperature=float(config.temperature),
    )


def chunked_paths(paths: Sequence[Path], chunk_size: int) -> Iterable[list[Path]]:
    """Split a list of file paths into small chunks.

    Args:
        paths: List of source scenario `.pkl` paths.
        chunk_size: Number of files per chunk.

    Yields:
        list[Path]: Path chunks of length at most ``chunk_size``.
    """
    chunk_size = max(1, int(chunk_size))
    for start in range(0, len(paths), chunk_size):
        yield list(paths[start : start + chunk_size])


def load_source_sample(source_path: Path) -> Mapping[str, Any]:
    """Load a single source WOMD pkl cache.

    Args:
        source_path: Source scenario `.pkl` path.

    Returns:
        Mapping[str, Any]: Source scenario cache.
    """
    with source_path.open("rb") as handle:
        sample = pickle.load(handle)
    if not isinstance(sample, Mapping):
        raise TypeError(f"source cache must be a mapping, got {type(sample).__name__}")
    return sample


def _copy_tensor(value: Tensor) -> Tensor:
    """Detach and copy a tensor onto the CPU.

    Args:
        value: Tensor to copy; any shape.

    Returns:
        Tensor: The ``detach().cpu().clone()`` result.
    """
    return value.detach().cpu().clone()


def initialize_rollout_state(source_sample: Mapping[str, Any]) -> dict[str, Tensor]:
    """Initialize the agent state for RoaD generation.

    Args:
        source_sample: Source scenario cache.

    Returns:
        dict[str, Tensor]: Agent state committed so far.
            ``position`` has shape ``[A, 91, 3]``.
            ``heading`` has shape ``[A, 91]``.
            ``velocity`` has shape ``[A, 91, 2]``.
            ``valid_mask`` has shape ``[A, 91]``.
    """
    agent = source_sample["agent"]
    state = {
        "position": _copy_tensor(agent["position"]),
        "heading": _copy_tensor(agent["heading"]),
        "velocity": _copy_tensor(agent["velocity"]),
        "valid_mask": _copy_tensor(agent["valid_mask"]).bool(),
    }
    state["position"][:, 11:] = state["position"][:, 10:11]
    state["heading"][:, 11:] = state["heading"][:, 10:11]
    state["velocity"][:, 11:] = 0.0
    state["valid_mask"][:, 11:] = False
    return state


def build_shifted_sample(
    source_sample: Mapping[str, Any],
    rollout_state: Mapping[str, Tensor],
    current_abs_step: int,
) -> dict[str, Any]:
    """Shift the current closed-loop time to raw step 10 of the model input.

    Args:
        source_sample: Source scenario cache.
        rollout_state: Agent state committed by RoaD so far.
            ``position`` has shape ``[A, 91, 3]``.
        current_abs_step: Step treated as "now" in the original 91-step frame.

    Returns:
        dict[str, Any]: Scenario cache for model input. Map info stays as in the
            source; only the agent time axis is re-anchored to the current step.
    """
    shifted = copy.deepcopy(source_sample)
    agent = copy.deepcopy(source_sample["agent"])
    total_steps = int(agent["position"].shape[1])
    source_steps = torch.arange(total_steps, dtype=torch.long) + int(current_abs_step) - 10
    in_range = (source_steps >= 0) & (source_steps < total_steps)
    safe_steps = source_steps.clamp(0, total_steps - 1)

    # Tensor shapes: position [A, 91, 3], heading [A, 91], velocity [A, 91, 2], valid_mask [A, 91]
    agent["position"] = rollout_state["position"][:, safe_steps].clone()
    agent["heading"] = rollout_state["heading"][:, safe_steps].clone()
    agent["velocity"] = rollout_state["velocity"][:, safe_steps].clone()
    agent["valid_mask"] = rollout_state["valid_mask"][:, safe_steps].clone() & in_range.unsqueeze(0)

    # The model's closed-loop rollout cache needs a valid 2s window after raw step 10.
    # To avoid using future GT, fill raw steps 11+ by repeating the current state.
    # position has shape [A, 91, 3], heading [A, 91], valid_mask [A, 91].
    current_position = agent["position"][:, 10:11].clone()
    current_heading = agent["heading"][:, 10:11].clone()
    current_valid = agent["valid_mask"][:, 10:11].clone()
    agent["position"][:, 11:] = current_position
    agent["heading"][:, 11:] = current_heading
    agent["velocity"][:, 11:] = 0.0
    agent["valid_mask"][:, 11:] = current_valid

    shifted["agent"] = agent
    return shifted


def _move_batch_to_device(batch: Batch, device: torch.device) -> Batch:
    """Move a PyG batch to the given device.

    Args:
        batch: PyG batch.
        device: Device the model lives on.

    Returns:
        Batch: The same batch moved to the device.
    """
    return batch.to(device)


def _to_repeated_batch(
    sample: Mapping[str, Any],
    repeat_count: int,
    transform: Callable[[Any], Any],
    device: torch.device,
) -> Batch:
    """Replicate the current scenario per candidate and build a model batch.

    Args:
        sample: Scenario cache anchored at the current step.
        repeat_count: Number of candidates to generate at once.
        transform: Validation/inference HeteroData transform.
        device: Device to put the batch on.

    Returns:
        Batch: Model input; total agent count is ``repeat_count * A``.
    """
    data_list = [transform(copy.deepcopy(sample)) for _ in range(int(repeat_count))]
    return _move_batch_to_device(Batch.from_data_list(data_list), device)


def extract_rollout_prediction(prediction: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """Extract the 10Hz rollout from the existing closed-loop inference output.

    Args:
        prediction: Decoder rollout result dict. Positions use ``pred_traj_10hz``
            or a compatible key name.

    Returns:
        tuple[Tensor, Tensor, Tensor]: Positions, headings, and validity masks,
            with shapes ``[N, T, 2]``, ``[N, T]``, and ``[N, T]`` respectively.
    """
    xy_key = next((key for key in ["pred_traj_10hz", "pred_pos_10hz", "pred_traj"] if key in prediction), None)
    head_key = next(
        (key for key in ["pred_head_10hz", "pred_heading_10hz", "pred_head"] if key in prediction),
        None,
    )
    valid_key = next(
        (key for key in ["pred_valid_10hz", "pred_traj_valid_10hz", "pred_valid"] if key in prediction),
        None,
    )
    if xy_key is None or head_key is None:
        raise KeyError(
            "RoaD generation requires rollout outputs with 10Hz position and heading. "
            f"Available keys: {sorted(prediction.keys())}"
        )

    xy = prediction[xy_key]
    heading = prediction[head_key]
    valid = prediction[valid_key] if valid_key is not None else None

    if xy.dim() == 4 and xy.shape[1] == 1:
        xy = xy[:, 0]
    elif xy.dim() == 4 and xy.shape[0] == 1:
        xy = xy.squeeze(0)
    if heading.dim() == 3 and heading.shape[1] == 1:
        heading = heading[:, 0]
    elif heading.dim() == 3 and heading.shape[0] == 1:
        heading = heading.squeeze(0)
    if valid is not None:
        if valid.dim() == 3 and valid.shape[1] == 1:
            valid = valid[:, 0]
        elif valid.dim() == 3 and valid.shape[0] == 1:
            valid = valid.squeeze(0)

    if xy.shape[-1] > 2:
        xy = xy[..., :2]
    if xy.dim() != 3 or xy.shape[-1] != 2:
        raise ValueError(f"rollout position must be [N,T,2], got {tuple(xy.shape)}.")
    if heading.dim() != 2:
        raise ValueError(f"rollout heading must be [N,T], got {tuple(heading.shape)}.")
    if valid is None:
        valid = torch.ones(xy.shape[:2], device=xy.device, dtype=torch.bool)
    return xy, heading, valid.bool()


@torch.no_grad()
def sample_candidate_micro_batch(
    model: Any,
    current_sample: Mapping[str, Any],
    transform: Callable[[Any], Any],
    config: RoadGenerationConfig,
    device: torch.device,
    repeat_count: int,
    seed: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate a micro-batch of candidate rollouts for the current scene.

    Args:
        model: Lightning model used for RoaD generation.
        current_sample: Sample shifted so the current step lands on raw step 10.
        transform: Validation/inference transform.
        config: RoaD generation config.
        device: Device the model and batch run on.
        repeat_count: Number of candidates to produce in this call.
        seed: Sampling seed.

    Returns:
        tuple[Tensor, Tensor, Tensor]: Candidate positions, headings, and validity
            masks, with shapes ``[M, A, 20, 2]``, ``[M, A, 20]``, and ``[M, A, 20]``.
    """
    was_training = bool(model.training)
    model.eval()
    model.token_processor.eval()
    batch = _to_repeated_batch(current_sample, repeat_count, transform, device)
    tokenized_map, agent_features = model.token_processor(batch)
    map_feature = model.encoder.encode_map(tokenized_map)
    rollout_cache = model.encoder.prepare_inference_cache(
        agent_features,
        map_feature,
    )
    prediction = model.encoder.rollout_from_cache(
        rollout_cache=rollout_cache,
        agent_features=agent_features,
        map_feature=map_feature,
        sampling_scheme=build_sampling_scheme(config),
        sampling_seed=int(seed),
        rollout_steps_2hz=math.ceil(config.selection_horizon_steps / config.commit_steps),
    )
    xy, heading, valid = extract_rollout_prediction(prediction)
    horizon = int(config.selection_horizon_steps)
    agent_count = int(current_sample["agent"]["position"].shape[0])
    expected_agent_count = int(repeat_count) * agent_count
    if xy.shape[0] != expected_agent_count:
        raise ValueError(
            "candidate rollout agent count mismatch: "
            f"expected={expected_agent_count}, actual={xy.shape[0]}"
        )
    if was_training:
        model.train()
    return (
        xy[:, :horizon].reshape(int(repeat_count), agent_count, horizon, 2).detach().cpu(),
        wrap_angle(heading[:, :horizon]).reshape(int(repeat_count), agent_count, horizon).detach().cpu(),
        valid[:, :horizon].reshape(int(repeat_count), agent_count, horizon).detach().cpu(),
    )


def sample_candidate_rollouts_for_block(
    model: Any,
    current_sample: Mapping[str, Any],
    transform: Callable[[Any], Any],
    config: RoadGenerationConfig,
    device: torch.device,
    seed_base: int,
    block_idx: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate K candidates for the current 0.5s block.

    Args:
        model: Lightning model used for RoaD generation.
        current_sample: Sample anchored at the current step.
        transform: Validation/inference transform.
        config: RoaD generation config.
        device: Device the model and batch run on.
        seed_base: Base seed for per-candidate seeds.
        block_idx: 0.5s block index within the full RoaD rollout.

    Returns:
        tuple[Tensor, Tensor, Tensor]: Candidate positions, headings, and validity
            masks, with shapes ``[K, A, 20, 2]``, ``[K, A, 20]``, and ``[K, A, 20]``.
    """
    xy_chunks: list[Tensor] = []
    heading_chunks: list[Tensor] = []
    valid_chunks: list[Tensor] = []
    made_count = 0
    micro_batch = max(1, int(config.candidate_micro_batch_size))
    while made_count < int(config.candidates_per_agent):
        repeat_count = min(micro_batch, int(config.candidates_per_agent) - made_count)
        xy, heading, valid = sample_candidate_micro_batch(
            model=model,
            current_sample=current_sample,
            transform=transform,
            config=config,
            device=device,
            repeat_count=repeat_count,
            seed=int(seed_base) + made_count * 104729,
        )
        xy_chunks.append(xy)
        heading_chunks.append(heading)
        valid_chunks.append(valid)
        made_count += repeat_count
    return torch.cat(xy_chunks, dim=0), torch.cat(heading_chunks, dim=0), torch.cat(valid_chunks, dim=0)


def _pad_future_window(value: Tensor, target_steps: int) -> Tensor:
    """Pad a short future window by repeating the last value.

    Args:
        value: Future tensor of shape ``[A, T, ...]``.
        target_steps: Target number of steps.

    Returns:
        Tensor: Tensor of shape ``[A, target_steps, ...]``.
    """
    if value.shape[1] >= target_steps:
        return value[:, :target_steps]
    pad_count = int(target_steps) - int(value.shape[1])
    if value.shape[1] == 0:
        pad_shape = (value.shape[0], target_steps, *value.shape[2:])
        return value.new_zeros(pad_shape)
    return torch.cat([value, value[:, -1:].expand(-1, pad_count, *value.shape[2:])], dim=1)


def select_one_block_by_corner_distance(
    candidate_xy: Tensor,
    candidate_heading: Tensor,
    gt_xy: Tensor,
    gt_heading: Tensor,
    gt_valid: Tensor,
    shape_lwh: Tensor,
    config: RoadGenerationConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pick the best candidate per agent for this block and return only the first 0.5s.

    Args:
        candidate_xy: K candidate positions of shape ``[K, A, 20, 2]``.
        candidate_heading: K candidate headings of shape ``[K, A, 20]``.
        gt_xy: GT future positions of shape ``[A, 20, 2]``.
        gt_heading: GT future headings of shape ``[A, 20]``.
        gt_valid: GT future validity mask of shape ``[A, 20]``.
        shape_lwh: Agent sizes of shape ``[A, 3]``.
        config: RoaD generation config.

    Returns:
        tuple[Tensor, Tensor, Tensor]: Committed positions, headings, and validity
            masks, with shapes ``[A, 5, 2]``, ``[A, 5]``, and ``[A, 5]``.
    """
    score = corner_distance_score(
        pred_xy=candidate_xy,
        pred_heading=candidate_heading,
        gt_xy=gt_xy,
        gt_heading=gt_heading,
        shape_lwh=shape_lwh,
        valid_mask=gt_valid,
    )
    best_candidate = score.argmin(dim=0)
    agent_index = torch.arange(candidate_xy.shape[1], device=candidate_xy.device)
    commit_steps = int(config.commit_steps)
    selected_xy = candidate_xy[best_candidate, agent_index, :commit_steps]
    selected_heading = candidate_heading[best_candidate, agent_index, :commit_steps]
    selected_valid = gt_valid[:, :commit_steps].bool()
    return selected_xy, wrap_angle(selected_heading), selected_valid


def commit_block_to_rollout_state(
    rollout_state: dict[str, Tensor],
    selected_xy: Tensor,
    selected_heading: Tensor,
    selected_valid: Tensor,
    future_xy: Tensor,
    future_heading: Tensor,
    future_valid: Tensor,
    block_idx: int,
    config: RoadGenerationConfig,
) -> None:
    """Write the selected 0.5s block into the generation state and final future.

    Args:
        rollout_state: Current state used to build the next block's input.
            ``position`` has shape ``[A, 91, 3]``.
        selected_xy: Selected candidate positions of shape ``[A, 5, 2]``.
        selected_heading: Selected candidate headings of shape ``[A, 5]``.
        selected_valid: Selected block validity mask of shape ``[A, 5]``.
        future_xy: Final RoaD future positions of shape ``[A, 80, 2]``.
        future_heading: Final RoaD future headings of shape ``[A, 80]``.
        future_valid: Final RoaD future validity mask of shape ``[A, 80]``.
        block_idx: 0.5s block index.
        config: RoaD generation config.

    Returns:
        None
    """
    future_start = int(block_idx) * int(config.commit_steps)
    future_end = min(future_start + int(config.commit_steps), int(config.rollout_steps))
    commit_count = future_end - future_start
    if commit_count <= 0:
        return

    absolute_start = 11 + future_start
    absolute_end = absolute_start + commit_count
    commit_xy = selected_xy[:, :commit_count]
    commit_heading = selected_heading[:, :commit_count]
    commit_valid = selected_valid[:, :commit_count]

    future_xy[:, future_start:future_end] = commit_xy
    future_heading[:, future_start:future_end] = commit_heading
    future_valid[:, future_start:future_end] = commit_valid
    rollout_state["position"][:, absolute_start:absolute_end, :2] = commit_xy
    rollout_state["heading"][:, absolute_start:absolute_end] = commit_heading
    rollout_state["valid_mask"][:, absolute_start:absolute_end] = commit_valid

    velocity = torch.zeros_like(rollout_state["velocity"])
    valid_pair = rollout_state["valid_mask"][:, 1:] & rollout_state["valid_mask"][:, :-1]
    velocity[:, 1:] = (rollout_state["position"][:, 1:, :2] - rollout_state["position"][:, :-1, :2]) / 0.1
    velocity[:, 1:] = velocity[:, 1:].masked_fill(~valid_pair.unsqueeze(-1), 0.0)
    rollout_state["velocity"] = velocity


@torch.no_grad()
def generate_single_road_rollout(
    model: Any,
    source_sample: Mapping[str, Any],
    transform: Callable[[Any], Any],
    config: RoadGenerationConfig,
    epoch_idx: int,
    rollout_idx: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate one RoaD closed-loop future for a single scenario.

    Args:
        model: Current Flow Matching model.
        source_sample: Source scenario cache.
        transform: Validation/inference transform.
        config: RoaD generation config.
        epoch_idx: Current RoaD fine-tuning epoch index.
        rollout_idx: Rollout index within the same scenario.
        device: Device the model and batch run on.

    Returns:
        tuple[Tensor, Tensor, Tensor]: RoaD future positions, headings, and validity
            masks, with shapes ``[A, 80, 2]``, ``[A, 80]``, and ``[A, 80]``.
    """
    agent = source_sample["agent"]
    rollout_state = initialize_rollout_state(source_sample)
    future_xy = _copy_tensor(agent["position"][:, 11:91, :2])
    future_heading = _copy_tensor(agent["heading"][:, 11:91])
    future_valid = _copy_tensor(agent["valid_mask"][:, 11:91]).bool()
    gt_xy_full = _copy_tensor(agent["position"][:, 11:91, :2])
    gt_heading_full = _copy_tensor(agent["heading"][:, 11:91])
    gt_valid_full = _copy_tensor(agent["valid_mask"][:, 11:91]).bool()
    shape_lwh = _copy_tensor(agent["shape"])

    num_blocks = math.ceil(int(config.rollout_steps) / int(config.commit_steps))
    for block_idx in range(num_blocks):
        current_abs_step = 10 + block_idx * int(config.commit_steps)
        current_sample = build_shifted_sample(source_sample, rollout_state, current_abs_step=current_abs_step)
        seed_base = (
            int(config.seed)
            + int(epoch_idx) * 1_000_003
            + int(rollout_idx) * 100_003
            + int(block_idx) * 10_007
        )
        candidate_xy, candidate_heading, _ = sample_candidate_rollouts_for_block(
            model=model,
            current_sample=current_sample,
            transform=transform,
            config=config,
            device=device,
            seed_base=seed_base,
            block_idx=block_idx,
        )
        future_start = block_idx * int(config.commit_steps)
        future_end = future_start + int(config.selection_horizon_steps)
        gt_xy = _pad_future_window(gt_xy_full[:, future_start:future_end], int(config.selection_horizon_steps))
        gt_heading = _pad_future_window(gt_heading_full[:, future_start:future_end], int(config.selection_horizon_steps))
        gt_valid = _pad_future_window(gt_valid_full[:, future_start:future_end], int(config.selection_horizon_steps)).bool()
        selected_xy, selected_heading, selected_valid = select_one_block_by_corner_distance(
            candidate_xy=candidate_xy,
            candidate_heading=candidate_heading,
            gt_xy=gt_xy,
            gt_heading=gt_heading,
            gt_valid=gt_valid,
            shape_lwh=shape_lwh,
            config=config,
        )
        commit_block_to_rollout_state(
            rollout_state=rollout_state,
            selected_xy=selected_xy,
            selected_heading=selected_heading,
            selected_valid=selected_valid,
            future_xy=future_xy,
            future_heading=future_heading,
            future_valid=future_valid,
            block_idx=block_idx,
            config=config,
        )
    return future_xy, wrap_angle(future_heading), future_valid


def _variant_output_path(variant_dir: Path, source_path: Path) -> Path:
    """Resolve the variant cache file path.

    Args:
        variant_dir: Output folder for this rollout index.
        source_path: Source WOMD cache path.

    Returns:
        Path: Output RoaD cache path.
    """
    return variant_dir / source_path.name


def generate_road_epoch_cache(
    model: Any,
    source_train_raw_dir: Path,
    epoch_dir: Path,
    transform: Callable[[Any], Any],
    config: RoadGenerationConfig,
    epoch_idx: int,
    device: torch.device,
    rank: int,
    world_size: int,
) -> int:
    """Generate this rank's share of the 3N RoaD caches for one epoch with the current model.

    Args:
        model: Pretrained or fine-tuned Flow Matching model.
        source_train_raw_dir: Source WOMD training cache folder.
        epoch_dir: RoaD cache root for this epoch.
        transform: Validation/inference transform.
        config: RoaD generation config.
        epoch_idx: Current epoch index, starting from 0.
        device: Device the model and batch run on.
        rank: Current process rank.
        world_size: Total number of processes.

    Returns:
        int: Number of `.pkl` files generated by this rank.
    """
    source_paths = sorted(p for p in Path(source_train_raw_dir).glob("*") if p.is_file())
    if len(source_paths) == 0:
        raise FileNotFoundError(f"No source WOMD cache files found under: {source_train_raw_dir}")

    variant_dirs = [epoch_dir / "all" / f"variant_{idx:02d}" for idx in range(config.rollouts_per_scenario)]
    for variant_dir in variant_dirs:
        variant_dir.mkdir(parents=True, exist_ok=True)

    rank = int(rank)
    world_size = max(1, int(world_size))
    rank_paths = source_paths[rank::world_size]
    generated = 0
    was_training = bool(model.training)
    model.eval()
    for source_path in rank_paths:
        source_sample = load_source_sample(source_path)
        for rollout_idx, variant_dir in enumerate(variant_dirs):
            output_path = _variant_output_path(variant_dir, source_path)
            if output_path.exists() and not config.overwrite_cache:
                continue
            selected_xy, selected_heading, selected_valid = generate_single_road_rollout(
                model=model,
                source_sample=source_sample,
                transform=transform,
                config=config,
                epoch_idx=epoch_idx,
                rollout_idx=rollout_idx,
                device=device,
            )
            road_sample = build_road_cache_sample(
                source_sample=source_sample,
                rollout_xy=selected_xy,
                rollout_heading=selected_heading,
                rollout_valid=selected_valid,
                rollout_index=rollout_idx,
                source_path=source_path,
            )
            road_sample["source_scenario_id"] = safe_scenario_id(source_sample, source_path)
            write_pickle(road_sample, output_path)
            generated += 1
    if was_training:
        model.train()
    return generated
