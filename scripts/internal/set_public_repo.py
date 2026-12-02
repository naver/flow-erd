# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Check or rewrite first-party repository references without private configuration.

The target defaults to the proposed naver/flow-erd destination. Checking URL
consistency does not establish repository availability or publication approval.
Third-party origins and asset hashes are preserved.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT_SUFFIXES = {
    ".cff",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".textproto",
    ".txt",
    ".yaml",
    ".yml",
}
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")
REPO_PATTERN = re.compile(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def tracked_text_files(root: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    )
    paths = [root / item.decode() for item in result.stdout.split(b"\0") if item]
    return [path for path in paths if path.suffix in TEXT_SUFFIXES and path.is_file()]


def first_party_references(root: Path) -> list[tuple[Path, str]]:
    references = []
    for path in tracked_text_files(root):
        relative = path.relative_to(root).as_posix()
        for line in path.read_text(encoding="utf-8").splitlines():
            if (
                (
                    relative == "CITATION.cff"
                    and line.startswith(("repository-code:", "license-url:"))
                )
                or (relative == "README.md" and line.strip().startswith("git clone "))
                or (
                    relative.startswith("configs/")
                    and re.match(r"\s*method_link:", line)
                )
            ):
                match = REPO_PATTERN.search(line)
                if match:
                    references.append((path, match.group().removesuffix(".git")))
    return references


def check_target(root: Path, target: str, source_url: str | None = None) -> list[Path]:
    references = first_party_references(root)
    if not references:
        raise ValueError(
            "no first-party repository references found; cannot verify destination"
        )
    found = {path for path, url in references if url != target}
    if source_url and source_url != target:
        found.update(
            path
            for path in tracked_text_files(root)
            if source_url in path.read_text(encoding="utf-8")
        )
    return sorted(found)


def rewrite(
    root: Path,
    *,
    org: str,
    name: str,
    branch: str,
    source_url: str | None = None,
    source_branch: str = "release",
) -> list[Path]:
    target = f"https://github.com/{org}/{name}"
    references = first_party_references(root)
    sources = {source_url} if source_url else {url for _, url in references}
    if not sources:
        raise ValueError(
            "no source URL found; provide --source-url or first-party metadata"
        )
    changed = []
    for path in tracked_text_files(root):
        text = path.read_text(encoding="utf-8")
        updated = text
        for source in sorted(sources, key=len, reverse=True):
            updated = updated.replace(
                f"{source}/blob/{source_branch}/", f"{target}/blob/{branch}/"
            )
            updated = updated.replace(source, target)
        if path.relative_to(root).as_posix() == "README.md":
            updated = updated.replace(
                f"git clone --branch {source_branch} {target}.git",
                f"git clone --branch {branch} {target}.git",
            )
            updated = updated.replace("cd Flow-ERD\n", f"cd {name}\n")
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed.append(path)
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--org", default="naver")
    parser.add_argument("--name", default="flow-erd")
    parser.add_argument("--branch", default="main")
    parser.add_argument(
        "--source-url",
        help="explicit old GitHub repository URL; otherwise inferred from first-party metadata",
    )
    parser.add_argument("--source-branch", default="release")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not NAME_PATTERN.fullmatch(args.name) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9-]*", args.org
    ):
        print("invalid organization or lowercase repository name", file=sys.stderr)
        return 2
    if args.source_url:
        args.source_url = args.source_url.rstrip("/").removesuffix(".git")
        if not REPO_PATTERN.fullmatch(args.source_url):
            print(
                "--source-url must be an HTTPS GitHub repository URL", file=sys.stderr
            )
            return 2
    if any(
        subprocess.run(
            ["git", "check-ref-format", "--branch", branch], capture_output=True
        ).returncode
        for branch in (args.branch, args.source_branch)
    ):
        print("invalid source or destination branch", file=sys.stderr)
        return 2
    root = args.root.resolve()
    target = f"https://github.com/{args.org}/{args.name}"
    try:
        if not args.check:
            for path in rewrite(
                root,
                org=args.org,
                name=args.name,
                branch=args.branch,
                source_url=args.source_url,
                source_branch=args.source_branch,
            ):
                print(f"rewrote {path.relative_to(root)}")
        remaining = check_target(root, target, args.source_url)
    except ValueError as error:
        print(f"CANNOT CHECK: {error}", file=sys.stderr)
        return 2
    for path in remaining:
        print(f"repository destination mismatch: {path.relative_to(root)}")
    if remaining:
        return 1
    print(
        f"OK repository references match {target}; approval and live access not checked"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
