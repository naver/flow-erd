#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Convert locally downloaded WOMD scenarios into the Flow-ERD SMART cache."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.memory_balanced_batch_sampler import (  # noqa: E402
    default_memory_metadata_cache_path,
    load_or_build_memory_metadata,
)
from src.data.dataset import is_cache_sample_path  # noqa: E402
from src.data.cache_schema import CONTINUOUS_AGENT_CACHE_VERSION  # noqa: E402
from scripts.internal.hardware import (  # noqa: E402
    H100_GPU_COUNT,
    detect_gpu_count,
    detect_gpu_names,
    validate_h100x8_host,
)
from scripts.internal.sidecar_contract import SIDECAR_EXPERIMENTS  # noqa: E402

VALID_SPLITS = ("training", "validation", "testing")
EXPECTED_SCENARIOS = {
    "training": 486_995,
    "validation": 44_097,
    "testing": 44_920,
}


def _count_files(path: Path, suffix: str | None = None) -> int:
    if not path.is_dir():
        return 0
    return sum(
        1
        for item in path.iterdir()
        if item.is_file() and (suffix is None or item.name.endswith(suffix))
    )


def verify_raw(input_root: Path, split: str) -> int:
    split_dir = input_root / split
    count = _count_files(split_dir)
    if count == 0:
        raise FileNotFoundError(
            f"No WOMD scenario files found under {split_dir}. "
            "Download WOMD separately and arrange it as INPUT_ROOT/{training,validation,testing}."
        )
    return count


def verify_cache(output_root: Path, split: str) -> tuple[int, int]:
    cache_count = _count_files(output_root / split, ".pkl")
    tfrecord_count = 0
    if split == "validation":
        tfrecord_count = _count_files(
            output_root / "validation_tfrecords_splitted", ".tfrecords"
        )
    return cache_count, tfrecord_count


def prepare_training_memory_metadata(
    output_root: Path, *, workers: int
) -> tuple[Path, int]:
    """Build reusable scenario-cost metadata once during cache preparation."""

    training_dir = output_root / "training"
    raw_paths = sorted(
        str(path) for path in training_dir.glob("*.pkl") if is_cache_sample_path(path)
    )
    if not raw_paths:
        raise FileNotFoundError(
            f"No SMART training cache files found under {training_dir}."
        )
    cache_path = default_memory_metadata_cache_path(raw_paths)
    metadata = load_or_build_memory_metadata(
        raw_paths,
        cache_path=str(cache_path),
        num_workers=workers,
        build_on_missing=True,
    )
    return cache_path, len(metadata)


def require_complete_flow_sidecars(
    output_root: Path, expected_samples: int
) -> dict[str, Path]:
    """Return complete AFM and ERD sidecar manifests for the training cache."""

    sidecar_dir = output_root / "flow_target_sidecars"
    manifests = sorted(sidecar_dir.glob("*/manifest.json"))
    complete: dict[str, Path] = {}
    for path in manifests:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            payload.get("version") == 2
            and payload.get("status") == "complete"
            and int(payload.get("sample_count", 0)) == int(expected_samples)
            and int(payload.get("continuous_agent_cache_version", -1))
            == CONTINUOUS_AGENT_CACHE_VERSION
            and payload.get("experiment") in SIDECAR_EXPERIMENTS
        ):
            complete[str(payload["experiment"])] = path
    missing = [name for name in SIDECAR_EXPERIMENTS if name not in complete]
    if not missing:
        return complete
    raise RuntimeError(
        "Flow target sidecars are missing or incomplete: "
        f"expected {expected_samples} samples for {', '.join(missing)} "
        f"under {sidecar_dir}."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--splits", nargs="+", choices=VALID_SPLITS, default=list(VALID_SPLITS)
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Accept a cache smaller than the reference WOMD release.",
    )
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    output_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "schema_version": 3,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "output_root": str(output_root),
        "splits": {},
    }

    for split in args.splits:
        raw_count = verify_raw(input_root, split)
        if not args.verify_only:
            command = [
                sys.executable,
                "-m",
                "src.data.preprocess_cli",
                "--input_dir",
                str(input_root),
                "--output_dir",
                str(output_root),
                "--split",
                split,
                "--num_workers",
                str(args.workers),
            ]
            if args.max_files is not None:
                command.extend(["--max_files", str(args.max_files)])
            subprocess.run(command, cwd=REPO_ROOT, check=True)

        cache_count, tfrecord_count = verify_cache(output_root, split)
        if args.max_files is None and not args.allow_partial:
            minimum = EXPECTED_SCENARIOS[split]
        else:
            minimum = 1
        if cache_count < minimum:
            raise SystemExit(
                f"Processed cache is incomplete for {split}: expected at least {minimum}, "
                f"found {cache_count} under {output_root / split}."
            )
        detail = f"raw={raw_count} cache={cache_count}"
        if split == "validation":
            if tfrecord_count < minimum:
                raise SystemExit(
                    "Validation TFRecord copies are incomplete: "
                    f"expected at least {minimum}, found {tfrecord_count}."
                )
            detail += f" validation_tfrecords={tfrecord_count}"
        print(f"OK {split}: {detail}")
        manifest["splits"][split] = {
            "raw_shards": raw_count,
            "cache_scenarios": cache_count,
            "validation_tfrecords": tfrecord_count,
            "expected_reference_scenarios": EXPECTED_SCENARIOS[split],
        }

    if "training" in args.splits:
        metadata_path, metadata_samples = prepare_training_memory_metadata(
            output_root, workers=args.workers
        )
        print(
            "OK training memory metadata: "
            f"samples={metadata_samples} cache={metadata_path}"
        )
        manifest["training_memory_metadata"] = {
            "path": str(metadata_path),
            "samples": metadata_samples,
        }

    if "training" in args.splits:
        training_samples = int(manifest["splits"]["training"]["cache_scenarios"])
        if not args.verify_only:
            try:
                validate_h100x8_host(detect_gpu_count(), detect_gpu_names())
            except RuntimeError as exc:
                raise SystemExit(f"Sidecar hardware check failed: {exc}") from exc
            sidecar_env = os.environ.copy()
            sidecar_env.setdefault("PYTHONUNBUFFERED", "1")
            for experiment in SIDECAR_EXPERIMENTS:
                command = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={H100_GPU_COUNT}",
                    str(
                        REPO_ROOT / "scripts" / "data" / "build_flow_target_sidecars.py"
                    ),
                    "--cache-root",
                    str(output_root),
                    "--experiment",
                    experiment,
                ]
                subprocess.run(command, cwd=REPO_ROOT, env=sidecar_env, check=True)
        sidecar_manifests = require_complete_flow_sidecars(
            output_root,
            expected_samples=training_samples,
        )
        for experiment, sidecar_manifest in sidecar_manifests.items():
            print(
                "OK Flow target sidecars: "
                f"experiment={experiment} manifest={sidecar_manifest}"
            )
        manifest["flow_target_sidecars"] = {
            name: str(path) for name, path in sidecar_manifests.items()
        }

    manifest_path = output_root / "flow_erd_cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"CACHE_MANIFEST={manifest_path}")
    print(f"FLOWERD_CACHE_ROOT={output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
