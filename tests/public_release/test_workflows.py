# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.internal.workflows import (
    DEFAULT_FINETUNE_CHECKPOINT,
    DEFAULT_PRETRAIN_CHECKPOINT,
    _checkpoint_uses_self_forced,
    _publish_latest_checkpoint,
    _verify_archive,
    build_evaluate_command,
    _require_cache,
    _require_sidecars,
    parse_args,
    validate_h100x8_host,
)

SCRIPT = Path("scripts/internal/workflows.py")


def run_dry(*args: str) -> str:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--dry-run", "--skip-preflight"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def test_pretrain_command_is_canonical_h100x8() -> None:
    output = run_dry(
        "pretrain",
        "--cache-root",
        "/tmp/cache with spaces",
        "--task-name",
        "h100x8 smoke",
    )
    assert "--nproc_per_node=8" in output
    assert "trainer.devices=8" in output
    assert "trainer.num_nodes=1" in output
    assert "cache with spaces" in output
    assert "h100x8 smoke" in output
    assert "experiment=afm_pretrain" in output
    assert "data.train_batch_size=20" in output
    assert "pre_bc_flow_control_8_h100" not in output


def test_finetune_command_uses_hardware_neutral_experiment_name() -> None:
    output = run_dry("finetune")
    assert "experiment=erd_finetune" in output
    assert "self_forced_npfm_h100_8" not in output
    assert str(DEFAULT_PRETRAIN_CHECKPOINT) in output
    assert "generated_estimator_init_path" not in output


def test_finetune_optional_estimator_override_is_explicit() -> None:
    output = run_dry(
        "finetune",
        "--checkpoint",
        "/tmp/custom-afm.ckpt",
        "--estimator-checkpoint",
        "/tmp/custom-estimator.ckpt",
    )
    assert "/tmp/custom-afm.ckpt" in output
    assert "generated_estimator_init_path" in output
    assert "/tmp/custom-estimator.ckpt" in output


def test_canonical_workflow_defaults_follow_the_local_checkpoint_chain() -> None:
    finetune = parse_args(["finetune"])
    evaluate = parse_args(["evaluate"])
    wosac = parse_args(["wosac"])

    assert finetune.checkpoint == DEFAULT_PRETRAIN_CHECKPOINT
    assert finetune.estimator_checkpoint is None
    assert evaluate.checkpoint == DEFAULT_FINETUNE_CHECKPOINT
    assert wosac.checkpoint == DEFAULT_FINETUNE_CHECKPOINT


def test_wosac_command_quotes_metadata() -> None:
    output = run_dry(
        "wosac",
        "--account-name",
        "public@example.com",
        "--author",
        "Jane Researcher",
        "--author",
        "John Researcher",
        "--affiliation",
        "Public Research Lab",
        "--description",
        "Flow-ERD: public release",
    )
    assert "sim_agents_submission.account_name" in output
    assert "public@example.com" in output
    assert "sim_agents_submission.authors" in output
    assert "Jane Researcher" in output
    assert "John Researcher" in output
    assert "sim_agents_submission.affiliation" in output
    assert "Public Research Lab" in output
    assert "Flow-ERD: public release" in output
    assert "n_rollout_closed_val=32" in output


def test_wosac_test_split_does_not_expose_test_batch_limit() -> None:
    output = run_dry(
        "wosac",
        "--split",
        "testing",
        "--account-name",
        "public@example.com",
        "--author",
        "Jane Researcher",
        "--affiliation",
        "Public Research Lab",
    )
    assert "trainer.limit_test_batches" not in output


@pytest.mark.parametrize(
    ("metadata", "expected_error"),
    [
        (
            ["--author", "Jane Researcher", "--affiliation", "Public Research Lab"],
            "Set --account-name or WOSAC_ACCOUNT_NAME",
        ),
        (
            [
                "--account-name",
                "public@example.com",
                "--affiliation",
                "Public Research Lab",
            ],
            "Set at least one --author",
        ),
        (
            [
                "--account-name",
                "public@example.com",
                "--author",
                "Jane Researcher",
            ],
            "Set --affiliation",
        ),
    ],
)
def test_wosac_rejects_missing_submitter_identity(
    metadata: list[str], expected_error: str
) -> None:
    env = os.environ.copy()
    env.pop("WOSAC_ACCOUNT_NAME", None)
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "wosac",
            *metadata,
            "--dry-run",
            "--skip-preflight",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 1
    assert expected_error in completed.stderr


def test_all_config_only_commands_are_constructible() -> None:
    common = ["--config-only", "--skip-preflight"]
    commands = [
        ["pretrain", *common],
        ["finetune", *common],
        ["evaluate", *common],
        [
            "wosac",
            *common,
            "--account-name",
            "public@example.com",
            "--author",
            "Jane Researcher",
            "--affiliation",
            "Public Research Lab",
        ],
    ]
    for command in commands:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), *command, "--dry-run"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "--cfg job --resolve" in completed.stdout


def test_archive_verifier_checks_submitter_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive = tmp_path / "submission.tar.gz"
    archive.touch()
    commands: list[list[str]] = []

    def capture(command: list[str], **_: object) -> None:
        commands.append(command)

    monkeypatch.setattr(subprocess, "run", capture)
    args = SimpleNamespace(
        rollouts=32,
        authors=["Jane Researcher", "John Researcher"],
        affiliation="Public Research Lab",
        account_name="public@example.com",
        smoke=True,
        expected_scenarios=44_920,
    )

    _verify_archive(args, archive)

    command = commands[0]
    assert command[command.index("--expected-authors") + 1] == (
        "Jane Researcher,John Researcher"
    )
    assert command[command.index("--expected-affiliation") + 1] == (
        "Public Research Lab"
    )


def test_evaluation_rejects_odd_rollout_count() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "evaluate",
            "--rollouts",
            "3",
            "--dry-run",
            "--skip-preflight",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1
    assert "must be even" in completed.stderr


def test_evaluation_smoke_uses_the_observed_distributed_scene_count() -> None:
    output = run_dry(
        "evaluate",
        "--rollouts",
        "2",
        "--smoke",
    )
    assert "model.model_config.scorer_scene_num=8" in output


def test_sidecars_must_cover_the_selected_cache(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    training = cache_root / "training"
    validation = cache_root / "validation"
    training.mkdir(parents=True)
    validation.mkdir()
    for index in range(9):
        (training / f"{index}.pkl").write_bytes(b"cache")
    (validation / "0.pkl").write_bytes(b"cache")

    for experiment in ("afm_pretrain", "erd_finetune"):
        sidecar_root = cache_root / "flow_target_sidecars" / experiment
        sidecar_root.mkdir(parents=True)
        (sidecar_root / "manifest.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "status": "complete",
                    "sample_count": 8,
                    "continuous_agent_cache_version": 1,
                    "experiment": experiment,
                }
            ),
            encoding="utf-8",
        )

    with pytest.raises(RuntimeError, match="selected training cache"):
        _require_sidecars(cache_root)

    (training / "8.pkl").unlink()
    _require_sidecars(cache_root)


def test_sidecar_directory_override_is_not_exposed() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "pretrain",
            "--flow-sidecar-dir",
            "/tmp/sidecars",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "unrecognized arguments" in completed.stderr


def test_wosac_validation_uses_validation_cache_and_reference_count(
    tmp_path: Path,
) -> None:
    validation = tmp_path / "validation"
    validation.mkdir()
    (validation / "scenario.pkl").write_bytes(b"cache")

    _require_cache(tmp_path, "wosac", "validation")
    with pytest.raises(FileNotFoundError):
        _require_cache(tmp_path, "wosac", "testing")

    args = parse_args(["wosac", "--split", "validation"])
    assert args.expected_scenarios == 44_097


def test_h100x8_inventory_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    validate_h100x8_host(8, ["NVIDIA H100 80GB HBM3"] * 8)
    with pytest.raises(RuntimeError, match="exactly 8 visible GPUs"):
        validate_h100x8_host(4, ["NVIDIA H100 80GB HBM3"] * 4)
    with pytest.raises(RuntimeError, match="eight NVIDIA H100 GPUs"):
        validate_h100x8_host(8, ["NVIDIA A100-SXM4-80GB"] * 8)
    monkeypatch.setenv("FLOWERD_ALLOW_NONREFERENCE_GPU", "1")
    validate_h100x8_host(8, ["NVIDIA A100-SXM4-80GB"] * 8)


def test_devices_override_is_not_exposed() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "pretrain", "--devices", "4"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "unrecognized arguments: --devices 4" in completed.stderr


def test_latest_checkpoint_pointer_uses_newest_completed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.internal.workflows as workflows

    monkeypatch.setattr(workflows, "REPO_ROOT", tmp_path)
    old = tmp_path / "logs" / "public_pretrain" / "runs" / "old" / "checkpoints"
    new = tmp_path / "logs" / "public_pretrain" / "runs" / "new" / "checkpoints"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    old_checkpoint = old / "epoch_last.ckpt"
    new_checkpoint = new / "epoch_last.ckpt"
    old_checkpoint.write_bytes(b"old")
    new_checkpoint.write_bytes(b"new")
    old_checkpoint.touch()
    new_checkpoint.touch()
    old_checkpoint_mtime = new_checkpoint.stat().st_mtime - 10
    os.utime(old_checkpoint, (old_checkpoint_mtime, old_checkpoint_mtime))

    pointer = _publish_latest_checkpoint("public_pretrain")

    assert pointer.is_symlink()
    assert pointer.resolve() == new_checkpoint.resolve()


def test_evaluation_enables_erd_checkpoint_modules(tmp_path: Path) -> None:
    checkpoint = tmp_path / "erd.ckpt"
    checkpoint.write_bytes(b"encoder.weight\0self_forced_generator_ema.weight")
    args = parse_args(["evaluate", "--checkpoint", str(checkpoint)])
    args.checkpoint_uses_self_forced = _checkpoint_uses_self_forced(checkpoint)

    command = build_evaluate_command(args)

    assert "model.model_config.self_forced.enabled=true" in command
