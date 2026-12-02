# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.internal import download_assets
from scripts.internal.download_assets import main


def _write_fixture_manifest(
    path: Path, *, source: Path, group: str, destination: str
) -> None:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "assets": [
                    {
                        "name": "fixture",
                        "group": group,
                        "default": True,
                        "destination": destination,
                        "url": source.as_uri(),
                        "sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_local_asset_download_and_verification(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"flow-erd-public-asset")
    manifest = tmp_path / "manifest.json"
    _write_fixture_manifest(
        manifest,
        source=source,
        group="test",
        destination="downloads/fixture.bin",
    )

    destination_root = tmp_path / "root"
    assert main(["--manifest", str(manifest), "--root", str(destination_root)]) == 0
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--root",
                str(destination_root),
                "--verify-only",
            ]
        )
        == 0
    )
    assert (
        destination_root / "downloads" / "fixture.bin"
    ).read_bytes() == source.read_bytes()


def test_checkpoint_download_includes_waymo_package(
    tmp_path: Path, capsys: object
) -> None:
    source = tmp_path / "source.ckpt"
    source.write_bytes(b"weight-only-fixture")
    manifest = tmp_path / "manifest.json"
    _write_fixture_manifest(
        manifest,
        source=source,
        group="checkpoints",
        destination="checkpoints/fixture.ckpt",
    )
    destination_root = tmp_path / "root"
    arguments = ["--manifest", str(manifest), "--root", str(destination_root)]

    assert main(arguments) == 0
    package = destination_root / "checkpoints"
    assert (package / "MODEL_CARDS.md").read_bytes() == Path(
        "docs/MODEL_CARDS.md"
    ).read_bytes()
    assert (package / "WAYMO_DATASET_LICENSE").read_bytes() == Path(
        "licenses/WAYMO_DATASET_LICENSE"
    ).read_bytes()
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "non-commercial use only" in output.lower()

    assert main([*arguments, "--verify-only"]) == 0
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "non-commercial use only" in output.lower()


def test_checked_in_manifest_has_unique_valid_assets() -> None:
    payload = json.loads(Path("assets/manifest.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    names = [asset["name"] for asset in payload["assets"]]
    destinations = [asset["destination"] for asset in payload["assets"]]
    assert len(names) == len(set(names))
    assert len(destinations) == len(set(destinations))
    for asset in payload["assets"]:
        assert len(asset["sha256"]) == 64
        int(asset["sha256"], 16)
        assert asset["url"].startswith("https://")

    map_tokens = next(
        asset for asset in payload["assets"] if asset["name"] == "map_tokens"
    )
    assert map_tokens["source"] == "rainmaker22/SMART"
    assert "/rainmaker22/SMART/0a312f3d" in map_tokens["url"]
    assert "Apache-2.0" in map_tokens["license"]


def test_code_only_manifest_has_no_pretrained_model_assets() -> None:
    payload = json.loads(Path("assets/manifest.json").read_text(encoding="utf-8"))
    assert [asset["name"] for asset in payload["assets"]] == ["map_tokens"]
    assert all(asset["group"] == "tokens" for asset in payload["assets"])
    assert not any(
        asset["destination"].endswith((".ckpt", ".pt", ".pth", ".safetensors"))
        for asset in payload["assets"]
    )
    model_cards = Path("docs/MODEL_CARDS.md").read_text(encoding="utf-8")
    agreement = Path("licenses/WAYMO_DATASET_LICENSE").read_text(encoding="utf-8")

    assert "does not distribute pretrained model checkpoints" in model_cards
    assert "Waymo Dataset License Agreement for Non-Commercial Use" in agreement
    assert "March 2025" in agreement
    assert len(agreement) > 5_000
    assert "NON-COMMERCIAL USE ONLY" in model_cards


def test_code_only_checkpoint_request_fails_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected_download(*args: object, **kwargs: object) -> None:
        raise AssertionError("code-only checkpoint request attempted a download")

    monkeypatch.setattr(download_assets, "materialize_asset", unexpected_download)
    assert main(["--group", "checkpoints", "--root", str(tmp_path)]) == 1
    assert "unknown assets=[] groups=['checkpoints']" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
