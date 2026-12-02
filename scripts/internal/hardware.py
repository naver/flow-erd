# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Hardware checks shared by the canonical public workflows."""

from __future__ import annotations

import os
import subprocess
from typing import Sequence


H100_GPU_COUNT = 8
ALLOW_NONREFERENCE_GPU_ENV = "FLOWERD_ALLOW_NONREFERENCE_GPU"


def detect_gpu_count() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        identifiers = [item.strip() for item in visible.split(",") if item.strip()]
        if not identifiers or identifiers == ["-1"]:
            return 0
        return len(identifiers)
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return 0
    return len([line for line in completed.stdout.splitlines() if line.strip()])


def detect_gpu_names() -> list[str]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def validate_h100x8_host(gpu_count: int, gpu_names: Sequence[str]) -> None:
    if gpu_count != H100_GPU_COUNT:
        raise RuntimeError(
            f"canonical workflows require exactly {H100_GPU_COUNT} visible GPUs, "
            f"found {gpu_count}"
        )
    if len(gpu_names) != H100_GPU_COUNT:
        inventory = ", ".join(gpu_names) if gpu_names else "unavailable"
        raise RuntimeError(
            "canonical workflows require eight NVIDIA H100 GPUs; "
            f"detected inventory: {inventory}"
        )
    if all("H100" in name.upper() for name in gpu_names):
        return
    if os.environ.get(ALLOW_NONREFERENCE_GPU_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return
    inventory = ", ".join(gpu_names) if gpu_names else "unavailable"
    raise RuntimeError(
        "canonical workflows require eight NVIDIA H100 GPUs; "
        f"detected inventory: {inventory}. Set {ALLOW_NONREFERENCE_GPU_ENV}=1 "
        "only to run a non-reference eight-GPU configuration."
    )
