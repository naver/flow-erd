#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Fail when a release contains likely secrets, private paths, or review aliases."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

try:
    from scripts.internal.publication_policy import EXPORT_EXCLUDED, code_only_findings
except ModuleNotFoundError:
    from publication_policy import EXPORT_EXCLUDED, code_only_findings


REPO_ROOT = Path(__file__).resolve().parents[2]
BINARY_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".gif",
    ".gz",
    ".ico",
    ".jpeg",
    ".jpg",
    ".npy",
    ".npz",
    ".pdf",
    ".pkl",
    ".png",
    ".pt",
    ".pth",
    ".tar",
    ".tfrecords",
    ".zip",
}
PATTERNS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"\b(?:ghp|github_pat)_[A-Za-z0-9_]{20,}\b"),
    "OpenAI token": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "review alias": re.compile(
        r"github\.com/anonymous|\banonymous review\b", re.IGNORECASE
    ),
    "non-English text": re.compile(r"[\u3131-\u318E\uAC00-\uD7A3]"),
}
# The company-specific rules name internal hosts and mounts, so they are kept in
# a module the public export drops. Their absence in the exported tree is the
# intended behaviour, not a gap: that tree must not contain what they match.
try:
    from scripts.internal.internal_patterns import (
        EXPORT_EXCLUDED as _NOT_PUBLISHED,
        SOURCE_PATTERNS as _INTERNAL,
    )
except ImportError:  # pragma: no cover - the published tree has no such module
    try:
        from internal_patterns import (  # type: ignore
            EXPORT_EXCLUDED as _NOT_PUBLISHED,
            SOURCE_PATTERNS as _INTERNAL,
        )
    except ImportError:
        _INTERNAL, _NOT_PUBLISHED = {}, ()
PATTERNS.update(_INTERNAL)
_NOT_PUBLISHED = tuple(set(_NOT_PUBLISHED) | set(EXPORT_EXCLUDED))

STRICT_PATTERNS = {
    "placeholder author": re.compile(r"\bAnonymous Authors?\b", re.IGNORECASE),
    "hard-coded password": re.compile(
        r"(?i)\b(?:password|passwd|secret)\s*[:=]\s*['\"][^'\"]{8,}['\"]"
    ),
}


def tracked_files() -> list[Path]:
    completed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    return [REPO_ROOT / item.decode() for item in completed.stdout.split(b"\0") if item]


def scan_file(path: Path, patterns: dict[str, re.Pattern[str]]) -> list[str]:
    # The scanner still skips itself: its own regex literals would match the
    # generic credential shapes. The company-specific names it used to carry
    # now live in internal_patterns.py, which the export drops.
    if path.resolve() == Path(__file__).resolve():
        return []
    if path.suffix.lower() in BINARY_SUFFIXES or path.stat().st_size > 2_000_000:
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    findings = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for label, pattern in patterns.items():
            if pattern.search(line):
                findings.append(f"{path.relative_to(REPO_ROOT)}:{line_number}: {label}")
    return findings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="reject model/data payloads and model download entries",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    patterns = dict(PATTERNS)
    if args.strict:
        patterns.update(STRICT_PATTERNS)
    paths = [path for path in tracked_files() if path.is_file()]
    findings = code_only_findings(REPO_ROOT, paths) if args.code_only else []
    scanned = 0
    for path in paths:
        # Files the export drops are never published, and they are the ones
        # that legitimately hold internal detail. Scanning them would make the
        # gate fail on review documents.
        if path.relative_to(REPO_ROOT).as_posix() in _NOT_PUBLISHED:
            continue
        scanned += 1
        findings.extend(scan_file(path, patterns))
    if findings:
        print("Release audit failed:")
        for finding in findings:
            print(f"- {finding}")
        return 1
    print(
        f"OK release_audit files={scanned} strict={args.strict} "
        f"not_published={len(_NOT_PUBLISHED)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
