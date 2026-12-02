#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Download and verify public Flow-ERD assets from a pinned manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "assets" / "manifest.json"
CHECKPOINT_PACKAGE_FILES = {
    "MODEL_CARDS.md": REPO_ROOT / "docs" / "MODEL_CARDS.md",
    "WAYMO_DATASET_LICENSE": REPO_ROOT / "licenses" / "WAYMO_DATASET_LICENSE",
}
CHECKPOINT_NOTICE = (
    "NOTICE: WOMD-trained checkpoints are for non-commercial use only under "
    "the Waymo Dataset License Agreement for Non-Commercial Use (March 2025)."
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != 1 or not isinstance(
        payload.get("assets"), list
    ):
        raise ValueError(f"unsupported asset manifest: {path}")
    return payload["assets"]


def resolve_url(asset: dict[str, Any]) -> str:
    env_name = asset.get("url_env")
    if env_name and os.environ.get(str(env_name)):
        return os.environ[str(env_name)]
    return str(asset.get("url") or "")


def select_assets(
    assets: list[dict[str, Any]], names: list[str], groups: list[str]
) -> list[dict[str, Any]]:
    if not names and not groups:
        return [asset for asset in assets if asset.get("default", False)]
    selected = [
        asset
        for asset in assets
        if asset.get("name") in names or asset.get("group") in groups
    ]
    known_names = {str(asset.get("name")) for asset in assets}
    known_groups = {str(asset.get("group")) for asset in assets}
    unknown_names = sorted(set(names) - known_names)
    unknown_groups = sorted(set(groups) - known_groups)
    if unknown_names or unknown_groups:
        raise ValueError(
            f"unknown assets={unknown_names} groups={unknown_groups}; "
            f"known assets={sorted(known_names)} groups={sorted(known_groups)}"
        )
    return selected


def _copy_url(url: str, destination: Path) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme in ("", "file"):
        source = Path(
            urllib.request.url2pathname(parsed.path if parsed.scheme else url)
        )
        if not source.is_file():
            raise FileNotFoundError(f"asset source not found: {source}")
        shutil.copyfile(source, destination)
        return

    request = urllib.request.Request(url, headers={"User-Agent": "Flow-ERD-assets/1.0"})
    try:
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            destination.open("wb") as out,
        ):
            shutil.copyfileobj(response, out, length=1024 * 1024)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Asset download failed. Confirm that the release asset is published or set "
            "the manifest's URL override environment variable."
        ) from exc


def materialize_asset(
    asset: dict[str, Any], *, root: Path, verify_only: bool, force: bool
) -> Path:
    name = str(asset["name"])
    expected = str(asset["sha256"]).lower()
    expected_size = int(asset.get("size_bytes", 0))
    destination = (root / str(asset["destination"])).resolve()
    if destination.is_file() and not force:
        actual = sha256_file(destination)
        size_matches = expected_size <= 0 or destination.stat().st_size == expected_size
        if actual == expected and size_matches:
            print(f"OK {name}: {destination}")
            return destination
        if verify_only:
            raise RuntimeError(
                f"checksum mismatch for {name}: expected {expected}, got {actual}"
            )

    if verify_only:
        raise FileNotFoundError(f"asset not found: {destination}")

    url = resolve_url(asset)
    if not url:
        env_name = asset.get("url_env")
        suffix = f" or set {env_name}" if env_name else ""
        raise RuntimeError(f"no download URL configured for {name}{suffix}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.part")
    partial.unlink(missing_ok=True)
    safe_url = urllib.parse.urlsplit(url)._replace(query="", fragment="").geturl()
    print(f"Downloading {name} from {safe_url}")
    try:
        _copy_url(url, partial)
        if expected_size > 0 and partial.stat().st_size != expected_size:
            raise RuntimeError(
                f"size mismatch for {name}: expected {expected_size}, "
                f"got {partial.stat().st_size}"
            )
        actual = sha256_file(partial)
        if actual != expected:
            raise RuntimeError(
                f"checksum mismatch for {name}: expected {expected}, got {actual}"
            )
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    print(f"OK {name}: {destination}")
    return destination


def materialize_checkpoint_package(
    assets: list[dict[str, Any]], *, root: Path, verify_only: bool
) -> None:
    directories = {
        (root / str(asset["destination"])).resolve().parent
        for asset in assets
        if asset.get("group") == "checkpoints"
    }
    if not directories:
        return

    for directory in sorted(directories):
        for filename, source in CHECKPOINT_PACKAGE_FILES.items():
            destination = directory / filename
            matches = (
                destination.is_file()
                and destination.read_bytes() == source.read_bytes()
            )
            if verify_only and not matches:
                raise RuntimeError(
                    f"checkpoint package file missing or changed: {destination}"
                )
            if not verify_only and not matches:
                directory.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
    print(CHECKPOINT_NOTICE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--asset", action="append", default=[])
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--list", action="store_true", dest="list_assets")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.manifest.expanduser().resolve()
    root = args.root.expanduser().resolve()
    assets = load_manifest(manifest_path)
    if args.list_assets:
        for asset in assets:
            default = " default" if asset.get("default", False) else ""
            print(
                f"{asset['name']} [{asset['group']}]{default} -> {asset['destination']}"
            )
        return 0

    try:
        selected = select_assets(assets, args.asset, args.group)
        if not selected:
            raise ValueError("no assets selected")
        for asset in selected:
            materialize_asset(
                asset,
                root=root,
                verify_only=args.verify_only,
                force=args.force,
            )
        materialize_checkpoint_package(
            selected,
            root=root,
            verify_only=args.verify_only,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
