# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path, PosixPath

import pytest

from scripts.internal.audit_checkpoints import (
    RELEASE_NOTICE,
    main as checkpoint_audit_main,
    sanitize_checkpoint,
    scan_checkpoint,
    verify_release_checkpoint,
)


try:
    from scripts.internal.internal_patterns import (
        SAMPLE_INTERNAL_NAMESPACE as _INTERNAL_NAMESPACE,
    )
except ImportError:  # pragma: no cover - the published tree has no such module
    _INTERNAL_NAMESPACE = None


def _checkpoint_fixture(path: Path, payload: object) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(payload))
    return path


def test_checkpoint_scanner_accepts_weight_metadata(tmp_path: Path) -> None:
    checkpoint = _checkpoint_fixture(
        tmp_path / "clean.ckpt",
        {"state_dict": {"layer.weight": "public"}},
    )
    result = scan_checkpoint(checkpoint)
    assert result["status"] == "clean"
    assert result["finding_counts"] == {}
    assert checkpoint_audit_main(["scan", str(checkpoint)]) == 0


def test_checkpoint_scanner_rejects_private_metadata(tmp_path: Path) -> None:
    payload = {
        "path": "/workspace/private/checkpoint.ckpt",
        "object": PosixPath("public"),
    }
    # The company-specific rules live in a module the public export drops, so
    # the name they match is planted only when that module is present. The
    # generic rules below are asserted either way.
    internal_cluster_checked = _INTERNAL_NAMESPACE is not None
    if internal_cluster_checked:
        payload["namespace"] = _INTERNAL_NAMESPACE

    checkpoint = _checkpoint_fixture(tmp_path / "dirty.ckpt", payload)
    result = scan_checkpoint(checkpoint)
    assert result["status"] == "findings"
    assert result["finding_counts"]["private_path"] >= 1
    assert result["finding_counts"]["non_weight_pickle_global"] >= 1
    if internal_cluster_checked:
        assert result["finding_counts"]["internal_cluster"] >= 1
    assert checkpoint_audit_main(["scan", str(checkpoint)]) == 1


def test_sanitizer_preserves_state_dict_exactly(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    source = tmp_path / "source.ckpt"
    state_dict = OrderedDict(
        weight=torch.arange(8, dtype=torch.float32).reshape(2, 4),
        counter=torch.tensor(3, dtype=torch.int64),
    )
    torch.save(
        {
            "state_dict": state_dict,
            "epoch": 7,
            "global_step": 11,
            "pytorch-lightning_version": "2.4.0",
            "hyper_parameters": {"path": "/workspace/private"},
            "optimizer_states": [{"secret": "user@example.com"}],
        },
        source,
    )
    destination = tmp_path / "sanitized.ckpt"
    agreement = "Waymo Dataset License Agreement for Non-Commercial Use (March 2025)\n"
    result = sanitize_checkpoint(
        source,
        destination,
        agreement_text=agreement,
    )

    restored = torch.load(destination, map_location="cpu", weights_only=True)
    assert torch.equal(restored["state_dict"]["weight"], state_dict["weight"])
    assert torch.equal(restored["state_dict"]["counter"], state_dict["counter"])
    assert result["tensor_equivalence"] == "exact"
    assert result["status"] == "clean"
    assert "hyper_parameters" in result["dropped_top_level_keys"]
    assert "optimizer_states" in result["dropped_top_level_keys"]
    assert restored["flow_erd_release"]["notice"] == RELEASE_NOTICE
    assert restored["flow_erd_release"]["waymo_dataset_license_agreement"] == agreement

    asset = {
        "name": "fixture_checkpoint",
        "destination": f"checkpoints/{destination.name}",
        "sha256": result["sha256"],
        "size_bytes": result["size_bytes"],
        "source_sha256": result["source_sha256"],
    }
    model_card = (
        "# Model cards\n\n"
        "NON-COMMERCIAL USE ONLY\n\n"
        "## fixture_checkpoint\n\n"
        f"- File: {destination.name}\n"
        f"- SHA-256: {result['sha256']}\n"
    )
    verification = verify_release_checkpoint(
        destination,
        asset=asset,
        agreement_text=agreement,
        model_card_text=model_card,
    )
    assert verification["status"] == "clean"
    assert verification["embedded_notice"] is True
    assert verification["embedded_agreement"] is True
