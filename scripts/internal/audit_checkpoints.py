#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Safely scan and sanitize trusted Flow-ERD release checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickletools
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "assets" / "manifest.json"
DEFAULT_AGREEMENT = ROOT / "licenses" / "WAYMO_DATASET_LICENSE"
DEFAULT_MODEL_CARD = ROOT / "docs" / "MODEL_CARDS.md"
SAFE_GLOBAL_PREFIXES = ("builtins.", "collections.", "torch.")
SENSITIVE_PATTERNS = {
    "credential": re.compile(
        rb"(?:github_pat_|ghp_|AKIA[0-9A-Z]{12}|sk-[A-Za-z0-9_-]{20})"
    ),
    "email": re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "private_ipv4": re.compile(
        rb"(?:10\.(?:[0-9]{1,3}\.){2}[0-9]{1,3}|"
        rb"192\.168\.(?:[0-9]{1,3}\.)[0-9]{1,3}|"
        rb"172\.(?:1[6-9]|2[0-9]|3[01])\.(?:[0-9]{1,3}\.)[0-9]{1,3})"
    ),
    "private_path": re.compile(
        rb"/(?:home|mnt|workspace|raid|Users)/[^\x00\r\n\t ]+", re.IGNORECASE
    ),
    "wandb_identity": re.compile(
        rb"(?:api\.wandb\.ai|WANDB_(?:API_KEY|ENTITY|PROJECT|RUN_ID)|"
        rb"wandb(?:[/_-])(?:entity|project|run_id|run|id)(?:[/_:=]|$))",
        re.IGNORECASE,
    ),
}

# Company-specific rules live in a module the public export drops, so that this
# scanner does not publish the internal names it exists to find.
try:
    from scripts.internal.internal_patterns import CHECKPOINT_PATTERNS as _INTERNAL
except ImportError:  # pragma: no cover - the published tree has no such module
    try:
        from internal_patterns import CHECKPOINT_PATTERNS as _INTERNAL  # type: ignore
    except ImportError:
        _INTERNAL = {}
SENSITIVE_PATTERNS.update(_INTERNAL)

ALLOWED_EMAILS = {b"open-dataset@waymo.com"}
RELEASE_NOTICE = (
    "NON-COMMERCIAL USE ONLY. This checkpoint was trained using the Waymo Open "
    "Dataset and is released under the Waymo Dataset License Agreement for "
    "Non-Commercial Use (March 2025). Any downstream use or modification is "
    "subject to that agreement."
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pickle_payloads(path: Path) -> Iterable[bytes]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith(".pkl"):
                    yield archive.read(name)
        return
    yield path.read_bytes()


def _pickle_strings_and_globals(payload: bytes) -> tuple[list[bytes], set[str]]:
    strings: list[bytes] = []
    globals_: set[str] = set()
    recent: list[str] = []
    for opcode, argument, _ in pickletools.genops(payload):
        if opcode.name in {
            "STRING",
            "BINSTRING",
            "SHORT_BINSTRING",
            "UNICODE",
            "BINUNICODE",
            "SHORT_BINUNICODE",
            "BINUNICODE8",
        }:
            value = (
                argument
                if isinstance(argument, str)
                else argument.decode("utf-8", errors="replace")
            )
            recent.append(value)
            strings.append(value.encode("utf-8", errors="replace"))
        elif opcode.name == "GLOBAL" and isinstance(argument, str):
            module, _, name = argument.partition(" ")
            globals_.add(f"{module}.{name}")
        elif opcode.name == "STACK_GLOBAL" and len(recent) >= 2:
            globals_.add(f"{recent[-2]}.{recent[-1]}")
    return strings, globals_


def scan_checkpoint(path: Path) -> dict[str, Any]:
    categories: Counter[str] = Counter()
    referenced_globals: set[str] = set()
    try:
        for payload in _pickle_payloads(path):
            strings, globals_ = _pickle_strings_and_globals(payload)
            referenced_globals.update(globals_)
            for value in strings:
                for label, pattern in SENSITIVE_PATTERNS.items():
                    matches = pattern.findall(value)
                    if label == "email":
                        matches = [
                            match for match in matches if match not in ALLOWED_EMAILS
                        ]
                    if matches:
                        categories[label] += len(matches)
    except (OSError, ValueError, EOFError) as exc:
        categories[f"unreadable:{type(exc).__name__}"] += 1

    unsafe_globals = sorted(
        item for item in referenced_globals if not item.startswith(SAFE_GLOBAL_PREFIXES)
    )
    if unsafe_globals:
        categories["non_weight_pickle_global"] += len(unsafe_globals)

    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "status": "clean" if not categories else "findings",
        "finding_counts": dict(sorted(categories.items())),
        "unsafe_globals": unsafe_globals,
    }


def _state_values_equal(left: Any, right: Any, torch: Any) -> bool:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return (
            left.dtype == right.dtype
            and left.shape == right.shape
            and torch.equal(left, right)
        )
    return type(left) is type(right) and left == right


def sanitize_checkpoint(
    source: Path,
    destination: Path,
    *,
    agreement_text: str,
) -> dict[str, Any]:
    import torch

    original = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(original, dict) or not isinstance(
        original.get("state_dict"), dict
    ):
        raise ValueError(f"not a Lightning state_dict checkpoint: {source}")

    source_state = original["state_dict"]
    release: dict[str, Any] = {
        "state_dict": source_state,
        "flow_erd_release": {
            "notice": RELEASE_NOTICE,
            "model_card": "docs/MODEL_CARDS.md",
            "source_checkpoint_sha256": sha256_file(source),
            "waymo_dataset_license_agreement": agreement_text,
        },
    }
    for key in ("epoch", "global_step", "pytorch-lightning_version"):
        if key in original and isinstance(original[key], (int, float, str)):
            release[key] = original[key]

    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(release, destination)
    restored = torch.load(destination, map_location="cpu", weights_only=True)
    restored_state = restored.get("state_dict")
    if not isinstance(restored_state, dict):
        raise RuntimeError("sanitized checkpoint lost state_dict")
    if list(source_state) != list(restored_state):
        raise RuntimeError("sanitized checkpoint changed state_dict key order")
    mismatches = [
        key
        for key in source_state
        if not _state_values_equal(source_state[key], restored_state[key], torch)
    ]
    if mismatches:
        raise RuntimeError(
            f"sanitized checkpoint changed {len(mismatches)} state values"
        )

    scan = scan_checkpoint(destination)
    if scan["status"] != "clean":
        raise RuntimeError(
            f"sanitized checkpoint still has findings: {scan['finding_counts']}"
        )
    kept = set(release)
    return {
        **scan,
        "source_sha256": sha256_file(source),
        "state_entries": len(source_state),
        "tensor_entries": sum(
            torch.is_tensor(value) for value in source_state.values()
        ),
        "tensor_equivalence": "exact",
        "dropped_top_level_keys": sorted(set(original) - kept),
    }


def verify_release_checkpoint(
    path: Path,
    *,
    asset: dict[str, Any],
    agreement_text: str,
    model_card_text: str,
) -> dict[str, Any]:
    """Verify a sanitized checkpoint and its mandatory release metadata."""
    import torch

    scan = scan_checkpoint(path)
    issues: list[str] = []
    expected_sha256 = str(asset.get("sha256", "")).lower()
    expected_size = int(asset.get("size_bytes", 0))
    if scan["status"] != "clean":
        issues.append("checkpoint privacy scan failed")
    if scan["sha256"] != expected_sha256:
        issues.append("SHA-256 does not match the asset manifest")
    if expected_size and scan["size_bytes"] != expected_size:
        issues.append("byte size does not match the asset manifest")

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # pragma: no cover - exact torch errors vary by version
        issues.append(f"weights-only load failed: {type(exc).__name__}")
        payload = {}
    state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
    metadata = payload.get("flow_erd_release") if isinstance(payload, dict) else None
    if not isinstance(state_dict, dict) or not state_dict:
        issues.append("state_dict is missing or empty")
    if not isinstance(metadata, dict):
        issues.append("flow_erd_release metadata is missing")
        metadata = {}
    if metadata.get("notice") != RELEASE_NOTICE:
        issues.append("non-commercial notice is missing or changed")
    if metadata.get("waymo_dataset_license_agreement") != agreement_text:
        issues.append("embedded Waymo agreement is missing or changed")
    if metadata.get("model_card") != "docs/MODEL_CARDS.md":
        issues.append("model-card reference is missing or changed")
    if metadata.get("source_checkpoint_sha256") != asset.get("source_sha256"):
        issues.append("source checkpoint SHA-256 does not match the manifest")

    required_model_card_text = (
        f"## {asset.get('name')}\n",
        path.name,
        expected_sha256,
        "NON-COMMERCIAL USE ONLY",
    )
    if any(item not in model_card_text for item in required_model_card_text):
        issues.append("model card does not identify this checkpoint and its terms")

    return {
        **scan,
        "status": "clean" if not issues else "findings",
        "issues": issues,
        "state_entries": len(state_dict) if isinstance(state_dict, dict) else 0,
        "embedded_notice": metadata.get("notice") == RELEASE_NOTICE,
        "embedded_agreement": metadata.get("waymo_dataset_license_agreement")
        == agreement_text,
    }


def _write_report(report: Path | None, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if report is None:
        print(rendered)
    else:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(rendered + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="Scan without unpickling")
    scan.add_argument("checkpoints", type=Path, nargs="+")
    scan.add_argument("--report", type=Path)

    sanitize = subparsers.add_parser(
        "sanitize", help="Sanitize trusted project checkpoints"
    )
    sanitize.add_argument("checkpoints", type=Path, nargs="+")
    sanitize.add_argument("--output-dir", type=Path, required=True)
    sanitize.add_argument("--agreement", type=Path, required=True)
    sanitize.add_argument("--report", type=Path)

    verify = subparsers.add_parser(
        "verify-package", help="Verify release weights, notices, and agreement"
    )
    verify.add_argument("checkpoints", type=Path, nargs="+")
    verify.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    verify.add_argument("--agreement", type=Path, default=DEFAULT_AGREEMENT)
    verify.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD)
    verify.add_argument("--report", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    missing = [path for path in args.checkpoints if not path.is_file()]
    if missing:
        print(
            f"ERROR: missing checkpoint(s): {', '.join(map(str, missing))}",
            file=sys.stderr,
        )
        return 2

    if args.command == "scan":
        results = [scan_checkpoint(path) for path in args.checkpoints]
        payload = {"schema_version": 1, "results": results}
        _write_report(args.report, payload)
        return int(any(item["status"] != "clean" for item in results))

    if args.command == "verify-package":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        assets = {
            Path(asset["destination"]).name: asset
            for asset in manifest.get("assets", [])
            if asset.get("group") == "checkpoints"
        }
        unknown = [path.name for path in args.checkpoints if path.name not in assets]
        if unknown:
            print(
                f"ERROR: checkpoint(s) missing from manifest: {', '.join(unknown)}",
                file=sys.stderr,
            )
            return 2
        agreement_text = args.agreement.read_text(encoding="utf-8")
        model_card_text = args.model_card.read_text(encoding="utf-8")
        results = [
            verify_release_checkpoint(
                path,
                asset=assets[path.name],
                agreement_text=agreement_text,
                model_card_text=model_card_text,
            )
            for path in args.checkpoints
        ]
        _write_report(args.report, {"schema_version": 1, "results": results})
        return int(any(item["status"] != "clean" for item in results))

    agreement = args.agreement.read_text(encoding="utf-8")
    results = [
        sanitize_checkpoint(
            path,
            args.output_dir / path.name,
            agreement_text=agreement,
        )
        for path in args.checkpoints
    ]
    _write_report(args.report, {"schema_version": 1, "results": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
