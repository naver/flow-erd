# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Portable boundaries for the code-only review and public export."""

from __future__ import annotations

import json
from pathlib import Path


REVIEW_ONLY_FILES = (
    "docs/RELEASE_REVIEW.md",
    "docs/PUBLIC_RELEASE_CHECKLIST.md",
)
PRIVATE_PREPARATION_FILES = (
    "docs/NAVER_REVIEW_REQUEST.md",
    "scripts/internal/internal_patterns.py",
)
# Other review records mark themselves within their first lines instead of
# being named here.
REVIEW_ONLY_MARKER = "review-only: excluded from the public export"


def _marked_review_only() -> tuple[str, ...]:
    root = Path(__file__).resolve().parents[2]
    found = []
    for base in ("docs", "tools"):
        for path in sorted((root / base).rglob("*")):
            if not path.is_file() or path.suffix not in {".md", ".py"}:
                continue
            with path.open(encoding="utf-8", errors="ignore") as handle:
                head = "".join(handle.readline() for _ in range(6))
            if REVIEW_ONLY_MARKER in head:
                found.append(path.relative_to(root).as_posix())
    return tuple(found)


EXPORT_EXCLUDED = REVIEW_ONLY_FILES + PRIVATE_PREPARATION_FILES + _marked_review_only()
REVIEW_COPY_EXCLUDED = PRIVATE_PREPARATION_FILES
PAYLOAD_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".engine",
    ".gz",
    ".npy",
    ".npz",
    ".onnx",
    ".parquet",
    ".pickle",
    ".pkl",
    ".pt",
    ".pth",
    ".safetensors",
    ".tar",
    ".tfrecord",
    ".tfrecords",
    ".zip",
}


def code_only_findings(root: Path, paths: list[Path]) -> list[str]:
    findings = []
    for path in paths:
        relative = path.relative_to(root)
        if path.suffix.lower() in PAYLOAD_SUFFIXES or relative.parts[0] in {
            "data",
            "checkpoints",
            "cache",
            "caches",
        }:
            findings.append(
                f"{relative.as_posix()}: model/data payload in code-only tree"
            )
    manifest_path = root / "assets/manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            assets = manifest["assets"]
            if not isinstance(assets, list):
                raise ValueError("assets must be a list")
            for asset in assets:
                if not isinstance(asset, dict):
                    raise ValueError("asset entries must be objects")
                if asset.get("name") != "map_tokens" or asset.get("group") != "tokens":
                    findings.append(
                        "assets/manifest.json: non-vocabulary asset in code-only release"
                    )
        except (KeyError, TypeError, ValueError) as error:
            findings.append(
                f"assets/manifest.json: invalid code-only manifest ({error})"
            )
    return findings
