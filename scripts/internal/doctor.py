#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Check whether a Flow-ERD environment is ready for a selected workflow."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "assets" / "manifest.json"
DEPENDENCIES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "lightning": "lightning",
    "pytorch_lightning": "pytorch-lightning",
    "torch_geometric": "torch-geometric",
    "torch_scatter": "torch-scatter",
    "torch_cluster": "torch-cluster",
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "tensorflow": "tensorflow-cpu",
    "jax": "jax",
    "jaxlib": "jaxlib",
    "ml_dtypes": "ml-dtypes",
    "waymo_open_dataset": "waymo-open-dataset-tf-2-12-0",
    "hydra": "hydra-core",
    "wandb": "wandb",
    "cv2": "opencv-python-headless",
}
EXPECTED_VERSIONS = {
    "torch": "2.4.1",
    "torchvision": "0.19.1",
    "lightning": "2.4.0",
    "pytorch-lightning": "2.6.5",
    "torch-geometric": "2.8.0",
    "torch-scatter": "2.1.2",
    "torch-cluster": "1.6.3",
    "numpy": "1.23.5",
    "scipy": "1.15.3",
    "pandas": "2.2.2",
    "scikit-learn": "1.5.1",
    "tensorflow-cpu": "2.12.0",
    "jax": "0.4.30",
    "jaxlib": "0.4.30",
    "ml-dtypes": "0.5.4",
    "hydra-core": "1.3.2",
    "wandb": "0.17.9",
    "opencv-python-headless": "4.10.0.84",
    "waymo-open-dataset-tf-2-12-0": "1.6.7",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record(results: list[dict[str, str]], level: str, name: str, detail: str) -> None:
    results.append({"level": level, "name": name, "detail": detail})


def _version_matches(actual: str, expected: str) -> bool:
    """Accept the pinned version with an optional wheel-local build suffix."""
    return actual == expected or actual.split("+", maxsplit=1)[0] == expected


def _check_dependencies(
    results: list[dict[str, str]], *, strict_versions: bool
) -> None:
    if not ((3, 11) <= sys.version_info[:2] < (3, 12)):
        _record(
            results,
            "ERROR",
            "python",
            f"expected Python 3.11.x, got {sys.version.split()[0]}",
        )
    else:
        _record(results, "OK", "python", sys.version.split()[0])

    for module_name, distribution_name in DEPENDENCIES.items():
        if importlib.util.find_spec(module_name) is None:
            _record(results, "ERROR", module_name, "not importable")
            continue
        try:
            version = metadata.version(distribution_name)
        except metadata.PackageNotFoundError:
            version = "installed"
        expected = EXPECTED_VERSIONS.get(distribution_name)
        if expected is not None and not _version_matches(version, expected):
            level = "ERROR" if strict_versions else "WARN"
            _record(results, level, module_name, f"reference {expected}, got {version}")
        else:
            _record(results, "OK", module_name, version)


def _check_gpu(results: list[dict[str, str]], require_gpu: bool) -> None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        gpus = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    except (FileNotFoundError, subprocess.SubprocessError):
        gpus = []
    if gpus:
        _record(results, "OK", "gpu", f"{len(gpus)} detected: {gpus[0]}")
    elif require_gpu:
        _record(results, "ERROR", "gpu", "no NVIDIA GPU detected")
    else:
        _record(
            results,
            "WARN",
            "gpu",
            "no NVIDIA GPU detected; CPU-only checks remain available",
        )


def _token_assets() -> list[dict[str, object]]:
    with MANIFEST_PATH.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    return [asset for asset in manifest["assets"] if asset["group"] == "tokens"]


def _check_tokens(results: list[dict[str, str]]) -> None:
    for asset in _token_assets():
        path = REPO_ROOT / str(asset["destination"])
        if not path.is_file():
            _record(results, "ERROR", str(asset["name"]), f"missing: {path}")
            continue
        actual = _sha256(path)
        expected = str(asset["sha256"])
        if actual != expected:
            _record(
                results, "ERROR", str(asset["name"]), f"checksum mismatch: {actual}"
            )
        else:
            _record(results, "OK", str(asset["name"]), expected)


def _count_files(path: Path, suffix: str) -> int:
    return sum(1 for item in path.glob(f"*{suffix}") if item.is_file())


def _check_cache(
    results: list[dict[str, str]], root: Path, workflow: str, split: str
) -> None:
    required_splits = {
        "pretrain": ("training", "validation"),
        "finetune": ("training", "validation"),
        "evaluate": ("validation",),
        "wosac": (split,),
    }.get(workflow, ())
    for split in required_splits:
        split_dir = root / split
        count = _count_files(split_dir, ".pkl") if split_dir.is_dir() else 0
        if count == 0:
            _record(
                results, "ERROR", f"cache:{split}", f"no .pkl files under {split_dir}"
            )
        else:
            _record(results, "OK", f"cache:{split}", f"{count} scenarios")
    if workflow in {"pretrain", "finetune", "evaluate"}:
        tfrecords = root / "validation_tfrecords_splitted"
        count = _count_files(tfrecords, ".tfrecords") if tfrecords.is_dir() else 0
        if count == 0:
            _record(
                results,
                "ERROR",
                "cache:validation_tfrecords",
                f"none under {tfrecords}",
            )
        else:
            _record(results, "OK", "cache:validation_tfrecords", f"{count} files")


def _check_checkpoint(
    results: list[dict[str, str]], checkpoint: Path | None, *, name: str = "checkpoint"
) -> None:
    if checkpoint is None:
        _record(results, "ERROR", name, f"--{name.replace('_', '-')} is required")
    elif not checkpoint.is_file():
        _record(results, "ERROR", name, f"not found: {checkpoint}")
    elif checkpoint.stat().st_size < 1024:
        _record(results, "ERROR", name, f"file is unexpectedly small: {checkpoint}")
    else:
        _record(
            results, "OK", name, f"{checkpoint} ({checkpoint.stat().st_size} bytes)"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workflow",
        choices=("setup", "pretrain", "finetune", "evaluate", "wosac"),
        default="setup",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path(
            os.environ.get("FLOWERD_CACHE_ROOT", REPO_ROOT / "data" / "smart_cache")
        ),
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--estimator-checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "testing"), default="testing")
    parser.add_argument("--strict-dependencies", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results: list[dict[str, str]] = []
    _check_dependencies(results, strict_versions=args.strict_dependencies)
    _check_gpu(results, args.require_gpu)
    if args.workflow != "setup":
        _check_tokens(results)
        _check_cache(
            results,
            args.cache_root.expanduser().resolve(),
            args.workflow,
            args.split,
        )
    if args.workflow in {"finetune", "evaluate", "wosac"}:
        checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
        _check_checkpoint(results, checkpoint)
    if args.workflow == "finetune":
        estimator = (
            args.estimator_checkpoint.expanduser().resolve()
            if args.estimator_checkpoint
            else None
        )
        _check_checkpoint(results, estimator, name="estimator_checkpoint")

    if args.json_output:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            print(f"{result['level']:5s} {result['name']}: {result['detail']}")

    errors = [result for result in results if result["level"] == "ERROR"]
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
