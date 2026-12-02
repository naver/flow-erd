#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Build the complete training Flow-target sidecar on one H100x8 node."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch_geometric.data import Batch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.internal.hardware import (  # noqa: E402
    H100_GPU_COUNT,
    detect_gpu_count,
    detect_gpu_names,
    validate_h100x8_host,
)
from scripts.internal.sidecar_contract import SIDECAR_EXPERIMENTS  # noqa: E402
from src.data.target_builder import WaymoTargetBuilderVal  # noqa: E402
from src.data.dataset import MultiDataset  # noqa: E402
from src.data.cache_schema import CONTINUOUS_AGENT_CACHE_VERSION  # noqa: E402
from src.controls.kinematics import (  # noqa: E402
    build_control_consumer_config,
)
from src.tokens.flow_token_processor import FlowTokenProcessor  # noqa: E402


SIDECAR_MANIFEST_VERSION = 2
SIDECAR_MANIFEST_NAME = "manifest.json"
SIDECAR_SHARD_MARKER_DIR = ".manifest_shards"
SIDECAR_SPLIT = "training"
STATUS_EVERY = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--experiment", choices=SIDECAR_EXPERIMENTS, required=True)
    return parser.parse_args()


def raw_path_list_hash(raw_paths: Sequence[str]) -> str:
    """Fingerprint the complete ordered SMART training-cache path list."""

    digest = hashlib.sha1()
    for path in raw_paths:
        resolved_path = Path(path).expanduser().resolve(strict=False)
        digest.update(str(resolved_path).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def build_signature(
    *,
    sidecar_root: Path,
    sample_count: int,
    raw_paths_hash: str,
    fingerprint: str,
    experiment: str,
) -> str:
    payload = {
        "sidecar_root": sidecar_root.expanduser().resolve(strict=False).as_posix(),
        "split": SIDECAR_SPLIT,
        "sample_count": int(sample_count),
        "raw_path_list_hash": str(raw_paths_hash),
        "fingerprint": str(fingerprint),
        "experiment": str(experiment),
        "continuous_agent_cache_version": CONTINUOUS_AGENT_CACHE_VERSION,
        "num_shards": H100_GPU_COUNT,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


def manifest_matches(
    manifest: dict[str, Any] | None,
    *,
    sample_count: int,
    raw_paths_hash: str,
    fingerprint: str,
    experiment: str,
) -> bool:
    if not manifest or manifest.get("version") != SIDECAR_MANIFEST_VERSION:
        return False
    if manifest.get("status") != "complete" or manifest.get("split") != SIDECAR_SPLIT:
        return False
    if int(manifest.get("sample_count", -1)) != int(sample_count):
        return False
    if manifest.get("raw_path_list_hash") != str(raw_paths_hash):
        return False
    if manifest.get("fingerprint") != str(fingerprint):
        return False
    if manifest.get("experiment") != str(experiment):
        return False
    if (
        int(manifest.get("continuous_agent_cache_version", -1))
        != CONTINUOUS_AGENT_CACHE_VERSION
    ):
        return False
    if int(manifest.get("num_shards", -1)) != H100_GPU_COUNT:
        return False
    completed = manifest.get("completed_shards")
    if not isinstance(completed, list) or len(completed) != H100_GPU_COUNT:
        return False
    covered = sum(
        int(item.get("processed", 0)) for item in completed if isinstance(item, dict)
    )
    return covered == int(sample_count)


def shard_marker_path(sidecar_root: Path, signature: str, shard_index: int) -> Path:
    return (
        sidecar_root
        / SIDECAR_SHARD_MARKER_DIR
        / signature
        / f"shard_{shard_index:05d}.json"
    )


def clear_shard_markers(sidecar_root: Path, signature: str) -> None:
    marker_dir = sidecar_root / SIDECAR_SHARD_MARKER_DIR / signature
    if not marker_dir.exists():
        return
    for path in marker_dir.glob("shard_*.json"):
        try:
            path.unlink()
        except OSError:
            pass


def read_completed_shards(
    *,
    sidecar_root: Path,
    signature: str,
) -> list[dict[str, Any]] | None:
    completed: list[dict[str, Any]] = []
    for shard_index in range(H100_GPU_COUNT):
        marker = read_json(shard_marker_path(sidecar_root, signature, shard_index))
        if not marker:
            return None
        if marker.get("build_signature") != signature:
            return None
        if int(marker.get("num_shards", -1)) != H100_GPU_COUNT:
            return None
        if int(marker.get("shard_index", -1)) != shard_index:
            return None
        completed.append(marker)
    return completed


def try_write_complete_manifest(
    *,
    sidecar_root: Path,
    sample_count: int,
    raw_paths_hash: str,
    fingerprint: str,
    experiment: str,
    signature: str,
) -> bool:
    completed_shards = read_completed_shards(
        sidecar_root=sidecar_root,
        signature=signature,
    )
    if completed_shards is None:
        return False
    covered = sum(int(item.get("processed", 0)) for item in completed_shards)
    if covered != int(sample_count):
        return False

    manifest = {
        "version": SIDECAR_MANIFEST_VERSION,
        "status": "complete",
        "split": SIDECAR_SPLIT,
        "sample_count": int(sample_count),
        "raw_path_list_hash": str(raw_paths_hash),
        "fingerprint": str(fingerprint),
        "experiment": str(experiment),
        "continuous_agent_cache_version": CONTINUOUS_AGENT_CACHE_VERSION,
        "num_shards": H100_GPU_COUNT,
        "build_signature": str(signature),
        "covered_sample_count": int(covered),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_shards": completed_shards,
    }
    write_json_atomic(sidecar_root / SIDECAR_MANIFEST_NAME, manifest)
    return True


def initialize_h100x8_worker() -> tuple[int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != H100_GPU_COUNT:
        raise RuntimeError(
            "Flow target sidecars require torchrun with exactly eight workers; "
            f"got WORLD_SIZE={world_size}. Use scripts/data/prepare_data.sh."
        )
    validate_h100x8_host(detect_gpu_count(), detect_gpu_names())
    if not torch.cuda.is_available() or torch.cuda.device_count() != H100_GPU_COUNT:
        raise RuntimeError(
            "Flow target sidecars require eight CUDA-visible NVIDIA H100 GPUs."
        )
    if not 0 <= local_rank < H100_GPU_COUNT:
        raise RuntimeError(f"Invalid LOCAL_RANK={local_rank} for H100x8 generation.")
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    return rank, local_rank


def scenario_id_from_data(data) -> str:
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


def main() -> None:
    args = parse_args()
    cache_root = args.cache_root.expanduser().resolve()
    rank, local_rank = initialize_h100x8_worker()

    config_dir = (REPO_ROOT / "configs").as_posix()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(
            config_name="run",
            overrides=[
                f"experiment={args.experiment}",
                f"paths.cache_root={cache_root}",
            ],
        )

    token_processor_cfg = build_control_consumer_config(
        OmegaConf.to_container(
            cfg.model.model_config.token_processor,
            resolve=True,
        ),
        cfg.model.model_config,
    )
    token_processor_cfg["flow_window_steps"] = int(
        cfg.model.model_config.flow_window_steps
    )
    processor = FlowTokenProcessor(**token_processor_cfg)
    processor.train()
    sidecar_root = processor.configure_flow_target_sidecar(cache_root)

    dataset = MultiDataset(
        (cache_root / SIDECAR_SPLIT).as_posix(),
        WaymoTargetBuilderVal(),
    )
    total = len(dataset)
    paths_hash = raw_path_list_hash(dataset.raw_paths)
    sidecar_root.mkdir(parents=True, exist_ok=True)
    signature = build_signature(
        sidecar_root=sidecar_root,
        sample_count=total,
        raw_paths_hash=paths_hash,
        fingerprint=processor._flow_target_sidecar_fingerprint,
        experiment=args.experiment,
    )
    manifest_path = sidecar_root / SIDECAR_MANIFEST_NAME
    if manifest_matches(
        read_json(manifest_path),
        sample_count=total,
        raw_paths_hash=paths_hash,
        fingerprint=processor._flow_target_sidecar_fingerprint,
        experiment=args.experiment,
    ):
        print(
            f"[sidecar] complete manifest already exists rank={rank}/8 "
            f"total={total} manifest={manifest_path}",
            flush=True,
        )
        dist.barrier()
        return

    if rank == 0:
        clear_shard_markers(sidecar_root, signature)
    dist.barrier()

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    processor.to(device)
    started = time.time()
    processed = 0
    written = 0
    skipped = 0
    print(
        f"[sidecar] rank={rank}/8 total={total} device={device} root={sidecar_root}",
        flush=True,
    )
    for index in range(rank, total, H100_GPU_COUNT):
        data = dataset[index]
        scenario_id = scenario_id_from_data(data)
        sidecar_path = processor._sidecar_path_for_scenario(scenario_id)
        if sidecar_path.exists():
            skipped += 1
        else:
            batch = Batch.from_data_list([data]).to(device)
            with torch.no_grad():
                processor.build_training_sidecar(batch)
            written += 1
        processed += 1
        if processed % STATUS_EVERY == 0:
            elapsed = time.time() - started
            rate = processed / max(elapsed, 1.0e-6)
            print(
                f"[sidecar] rank={rank}/8 processed={processed} "
                f"last_index={index + 1}/{total} written={written} skipped={skipped} "
                f"rate={rate:.2f} samples/s",
                flush=True,
            )

    elapsed = time.time() - started
    marker = {
        "version": SIDECAR_MANIFEST_VERSION,
        "build_signature": signature,
        "shard_index": rank,
        "num_shards": H100_GPU_COUNT,
        "processed": processed,
        "written": written,
        "skipped": skipped,
        "elapsed_sec": elapsed,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json_atomic(shard_marker_path(sidecar_root, signature, rank), marker)
    dist.barrier()
    if rank == 0 and try_write_complete_manifest(
        sidecar_root=sidecar_root,
        sample_count=total,
        raw_paths_hash=paths_hash,
        fingerprint=processor._flow_target_sidecar_fingerprint,
        experiment=args.experiment,
        signature=signature,
    ):
        print(f"[sidecar] complete manifest written: {manifest_path}", flush=True)
    dist.barrier()
    print(
        f"[sidecar] done rank={rank}/8 processed={processed} total={total} "
        f"written={written} skipped={skipped} elapsed={elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
