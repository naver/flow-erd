#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Canonical single-node H100x8 Flow-ERD workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.internal.hardware import (  # noqa: E402
    H100_GPU_COUNT,
    detect_gpu_count,
    detect_gpu_names,
    validate_h100x8_host,
)
from src.data.cache_schema import CONTINUOUS_AGENT_CACHE_VERSION  # noqa: E402
from scripts.internal.sidecar_contract import SIDECAR_EXPERIMENTS  # noqa: E402

DEFAULT_CACHE_ROOT = REPO_ROOT / "data" / "smart_cache"
DEFAULT_PRETRAIN_CHECKPOINT = REPO_ROOT / "logs" / "public_pretrain" / "latest.ckpt"
DEFAULT_FINETUNE_CHECKPOINT = REPO_ROOT / "logs" / "public_finetune" / "latest.ckpt"
TOKEN_PATHS = (REPO_ROOT / "src" / "tokens" / "map_tokens.pkl",)


def hydra_string(value: object) -> str:
    """Encode an arbitrary string as one Hydra override value."""
    return json.dumps(str(value))


def _asset_hashes() -> dict[Path, str]:
    manifest_path = REPO_ROOT / "assets" / "manifest.json"
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    return {
        (REPO_ROOT / asset["destination"]).resolve(): str(asset["sha256"])
        for asset in manifest["assets"]
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file(path: Path, label: str, hashes: dict[Path, str]) -> None:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    expected = hashes.get(resolved)
    if expected:
        actual = _sha256(resolved)
        if actual != expected:
            raise RuntimeError(
                f"{label} checksum mismatch: expected {expected}, got {actual}"
            )


def _stream_contains_any(handle: BinaryIO, signatures: tuple[bytes, ...]) -> bool:
    overlap = max(map(len, signatures)) - 1
    tail = b""
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        window = tail + chunk
        if any(signature in window for signature in signatures):
            return True
        tail = window[-overlap:]
    return False


def _checkpoint_uses_self_forced(checkpoint_path: Path) -> bool:
    signatures = (
        b"self_forced_target_teacher.",
        b"self_forced_generated_estimator.",
        b"self_forced_generator_ema.",
    )
    if zipfile.is_zipfile(checkpoint_path):
        with zipfile.ZipFile(checkpoint_path) as archive:
            state_entries = [
                name for name in archive.namelist() if name.endswith("data.pkl")
            ]
            for name in state_entries:
                with archive.open(name) as handle:
                    if _stream_contains_any(handle, signatures):
                        return True
            return False
    with checkpoint_path.open("rb") as handle:
        return _stream_contains_any(handle, signatures)


def _require_cache(
    cache_root: Path, workflow: str, wosac_split: str | None = None
) -> None:
    required = {
        "pretrain": ("training", "validation", "validation_tfrecords_splitted"),
        "finetune": ("training", "validation", "validation_tfrecords_splitted"),
        "evaluate": ("validation", "validation_tfrecords_splitted"),
        "wosac": (wosac_split or "testing",),
    }[workflow]
    for name in required:
        path = cache_root / name
        suffix = ".tfrecords" if name.endswith("tfrecords_splitted") else ".pkl"
        if not path.is_dir() or not any(
            item.is_file() and item.name.endswith(suffix) for item in path.iterdir()
        ):
            raise FileNotFoundError(
                f"required cache directory is empty or missing: {path}"
            )


def _require_sidecars(cache_root: Path) -> None:
    sidecar_dir = cache_root / "flow_target_sidecars"
    manifests = sorted(sidecar_dir.glob("*/manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"no Flow target sidecar manifest under {sidecar_dir}")
    valid: dict[str, tuple[Path, dict]] = {}
    for path in manifests:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            payload.get("version") == 2
            and payload.get("status") == "complete"
            and int(payload.get("continuous_agent_cache_version", -1))
            == CONTINUOUS_AGENT_CACHE_VERSION
            and payload.get("experiment") in SIDECAR_EXPERIMENTS
        ):
            valid[str(payload["experiment"])] = (path, payload)
    if not valid:
        raise RuntimeError("no completed Flow target sidecar manifest was found")

    training_count = sum(1 for path in (cache_root / "training").glob("*.pkl"))
    missing = [
        experiment
        for experiment in SIDECAR_EXPERIMENTS
        if experiment not in valid
        or int(valid[experiment][1].get("sample_count", 0)) != training_count
    ]
    if missing:
        raise RuntimeError(
            "Flow target sidecars do not cover the selected training cache: "
            f"require exactly {training_count} samples for {', '.join(missing)}"
        )


def preflight(args: argparse.Namespace) -> None:
    hashes = _asset_hashes()
    for path in TOKEN_PATHS:
        _require_file(path, "token asset", hashes)
    _require_cache(args.cache_root, args.workflow, getattr(args, "split", None))
    if args.workflow != "pretrain":
        checkpoint_label = "model checkpoint"
        if (
            args.workflow == "finetune"
            and args.checkpoint == DEFAULT_PRETRAIN_CHECKPOINT
        ):
            checkpoint_label = (
                "local AFM checkpoint (run ./scripts/training/pretrain_afm.sh first, "
                "or pass --checkpoint PATH)"
            )
        elif (
            args.workflow in {"evaluate", "wosac"}
            and args.checkpoint == DEFAULT_FINETUNE_CHECKPOINT
        ):
            checkpoint_label = (
                "local ERD checkpoint (run ./scripts/training/finetune_erd.sh first, "
                "or pass --checkpoint PATH)"
            )
        _require_file(args.checkpoint, checkpoint_label, hashes)
    if args.workflow == "finetune" and args.estimator_checkpoint is not None:
        _require_file(
            args.estimator_checkpoint,
            "optional generated-estimator checkpoint",
            hashes,
        )
    if args.workflow in {"pretrain", "finetune"}:
        _require_sidecars(args.cache_root)


def _torch_command(config_only: bool) -> list[str]:
    if config_only:
        return [sys.executable, "-m", "src.entrypoints.run"]
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={H100_GPU_COUNT}",
        "-m",
        "src.entrypoints.run",
    ]


def _common_overrides(args: argparse.Namespace) -> list[str]:
    return [
        f"paths.cache_root={hydra_string(args.cache_root)}",
        f"paths.log_dir={hydra_string(REPO_ROOT / 'logs')}",
        f"task_name={hydra_string(args.task_name)}",
        f"seed={args.seed}",
        f"trainer.devices={H100_GPU_COUNT}",
        "++trainer.num_nodes=1",
        f"data.num_workers={args.num_workers}",
        f"logger.wandb.offline={'false' if args.online else 'true'}",
    ]


def _finalize_command(args: argparse.Namespace, command: list[str]) -> list[str]:
    command.extend(args.hydra_override)
    if args.config_only:
        command.extend(["--cfg", "job", "--resolve"])
    return command


def build_pretrain_command(args: argparse.Namespace) -> list[str]:
    command = _torch_command(args.config_only)
    command.extend(
        [
            "experiment=afm_pretrain",
            "action=fit",
            *_common_overrides(args),
            f"trainer.max_epochs={args.max_epochs}",
            f"trainer.check_val_every_n_epoch={args.validate_every}",
        ]
    )
    if args.train_batch_size is not None:
        command.append(f"data.train_batch_size={args.train_batch_size}")
    if args.smoke:
        command.extend(
            [
                "trainer.max_epochs=1",
                "trainer.limit_val_batches=0",
                "data.train_batch_size=1",
                "data.val_batch_size=1",
                "callbacks.model_checkpoint=null",
                "callbacks.epoch_last_checkpoint=null",
            ]
        )
    return _finalize_command(args, command)


def build_finetune_command(args: argparse.Namespace) -> list[str]:
    command = _torch_command(args.config_only)
    command.extend(
        [
            "experiment=erd_finetune",
            "action=finetune",
            *_common_overrides(args),
            f"ckpt_path={hydra_string(args.checkpoint)}",
            f"data.train_batch_size={args.train_batch_size or 48}",
            f"trainer.max_epochs={args.max_epochs}",
            f"data.train_epoch_sample_fraction={args.train_fraction}",
            f"model.model_config.self_forced.entropy_beta={args.entropy_beta}",
        ]
    )
    if args.estimator_checkpoint is not None:
        command.append(
            "model.model_config.self_forced.generated_estimator_init_path="
            f"{hydra_string(args.estimator_checkpoint)}"
        )
    if args.smoke:
        command.extend(
            [
                "trainer.max_epochs=1",
                "trainer.limit_val_batches=0",
                "data.train_batch_size=1",
                "data.train_epoch_sample_fraction=1.0",
                "callbacks.model_checkpoint=null",
                "callbacks.epoch_last_checkpoint=null",
            ]
        )
    return _finalize_command(args, command)


def build_evaluate_command(args: argparse.Namespace) -> list[str]:
    command = _torch_command(args.config_only)
    command.extend(
        [
            "experiment=local_val_flow",
            "action=validate",
            *_common_overrides(args),
            f"ckpt_path={hydra_string(args.checkpoint)}",
            f"trainer.limit_val_batches={1 if args.smoke else args.limit_batches}",
            f"data.val_batch_size={1 if args.smoke else args.eval_batch_size}",
            f"model.model_config.n_rollout_closed_val={args.rollouts}",
        ]
    )
    if args.checkpoint_uses_self_forced:
        command.append("model.model_config.self_forced.enabled=true")
    if args.smoke:
        command.append(f"model.model_config.scorer_scene_num={H100_GPU_COUNT}")
    return _finalize_command(args, command)


def build_wosac_command(args: argparse.Namespace) -> list[str]:
    action = "test" if args.split == "testing" else "validate"
    batch_key = "test_batch_size" if action == "test" else "val_batch_size"
    command = _torch_command(args.config_only)
    command.extend(
        [
            "experiment=sim_agents_sub_flow",
            f"action={action}",
            *_common_overrides(args),
            f"ckpt_path={hydra_string(args.checkpoint)}",
            f"data.{batch_key}={1 if args.smoke else args.eval_batch_size}",
            f"model.model_config.n_rollout_closed_val={args.rollouts}",
            "model.model_config.sim_agents_submission.account_name="
            f"{hydra_string(args.account_name)}",
            "model.model_config.sim_agents_submission.authors="
            f"{json.dumps(args.authors)}",
            "model.model_config.sim_agents_submission.affiliation="
            f"{hydra_string(args.affiliation)}",
            "model.model_config.sim_agents_submission.description="
            f"{hydra_string(args.description)}",
        ]
    )
    if args.checkpoint_uses_self_forced:
        command.append("model.model_config.self_forced.enabled=true")
    if action == "validate":
        command.append(f"trainer.limit_val_batches={1 if args.smoke else 1.0}")
    return _finalize_command(args, command)


BUILDERS = {
    "pretrain": build_pretrain_command,
    "finetune": build_finetune_command,
    "evaluate": build_evaluate_command,
    "wosac": build_wosac_command,
}


def _write_launch_record(args: argparse.Namespace, command: Sequence[str]) -> None:
    launch_dir = REPO_ROOT / "logs" / args.task_name
    launch_dir.mkdir(parents=True, exist_ok=True)
    record = launch_dir / "launch_command.txt"
    timestamp = datetime.now(timezone.utc).isoformat()
    record.write_text(
        f"# generated_at={timestamp}\n{shlex.join(command)}\n",
        encoding="utf-8",
    )


def _find_archive(task_name: str) -> Path:
    run_root = REPO_ROOT / "logs" / task_name / "runs"
    archives = sorted(
        run_root.glob("*/sim_agents_2025_submission.tar.gz"),
        key=lambda path: path.stat().st_mtime,
    )
    if not archives:
        raise FileNotFoundError(f"no WOSAC archive found under {run_root}")
    return archives[-1]


def _publish_latest_checkpoint(task_name: str) -> Path:
    run_root = REPO_ROOT / "logs" / task_name / "runs"
    checkpoints = sorted(
        run_root.glob("*/checkpoints/epoch_last.ckpt"),
        key=lambda path: path.stat().st_mtime,
    )
    if not checkpoints:
        raise FileNotFoundError(f"no completed checkpoint found under {run_root}")

    checkpoint = checkpoints[-1].resolve()
    pointer = REPO_ROOT / "logs" / task_name / "latest.ckpt"
    pointer.unlink(missing_ok=True)
    pointer.symlink_to(os.path.relpath(checkpoint, start=pointer.parent))
    return pointer


def _verify_archive(args: argparse.Namespace, archive: Path) -> None:
    command = [
        sys.executable,
        str(
            REPO_ROOT / "scripts" / "evaluation" / "verify_waymo_submission_archive.py"
        ),
        "--archive",
        str(archive),
        "--expected-rollouts-per-scenario",
        str(args.rollouts),
        "--expected-steps-per-trajectory",
        "80",
        "--expected-method-name",
        "Flow-ERD",
        "--expected-authors",
        ",".join(args.authors),
        "--expected-affiliation",
        args.affiliation,
        "--expected-account-name",
        args.account_name,
        "--require-closed-loop-ack",
    ]
    if args.smoke:
        command.extend(["--min-scenarios", "1"])
    else:
        command.extend(["--expected-scenarios", str(args.expected_scenarios)])
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _add_common(parser: argparse.ArgumentParser, workflow: str) -> None:
    parser.set_defaults(workflow=workflow)
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path(os.environ.get("FLOWERD_CACHE_ROOT", DEFAULT_CACHE_ROOT)),
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--task-name", default=f"public_{workflow}")
    parser.add_argument("--seed", type=int, default=817)
    parser.add_argument(
        "--online", action="store_true", help="Enable online W&B logging."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument(
        "--hydra-override",
        action="append",
        default=[],
        help="Additional Hydra override; may be specified multiple times.",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="workflow", required=True)

    pretrain = subparsers.add_parser("pretrain", help="Pretrain the AFM backbone.")
    _add_common(pretrain, "pretrain")
    pretrain.add_argument("--train-batch-size", type=int, default=20)
    pretrain.add_argument("--max-epochs", type=int, default=64)
    pretrain.add_argument("--validate-every", type=int, default=32)

    finetune = subparsers.add_parser("finetune", help="Fine-tune AFM with DMD/ERD.")
    _add_common(finetune, "finetune")
    finetune.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_PRETRAIN_CHECKPOINT,
        help=(
            "AFM checkpoint to fine-tune. Defaults to the checkpoint created by "
            "the canonical pretrain workflow."
        ),
    )
    finetune.add_argument(
        "--estimator-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional generated-estimator initialization checkpoint. When omitted, "
            "all ERD networks initialize from --checkpoint."
        ),
    )
    finetune.add_argument("--entropy-beta", type=float, default=1.0)
    finetune.add_argument("--train-batch-size", type=int, default=48)
    finetune.add_argument("--train-fraction", type=float, default=0.5)
    finetune.add_argument("--max-epochs", type=int, default=16)

    evaluate = subparsers.add_parser("evaluate", help="Run deterministic validation.")
    _add_common(evaluate, "evaluate")
    evaluate.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_FINETUNE_CHECKPOINT,
        help=(
            "ERD checkpoint to evaluate. Defaults to the checkpoint created by "
            "the canonical fine-tune workflow."
        ),
    )
    evaluate.add_argument("--limit-batches", type=int, default=60)
    evaluate.add_argument("--eval-batch-size", type=int, default=4)
    evaluate.add_argument("--rollouts", type=int, default=32)

    wosac = subparsers.add_parser("wosac", help="Generate and verify a WOSAC archive.")
    _add_common(wosac, "wosac")
    wosac.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_FINETUNE_CHECKPOINT,
        help=(
            "ERD checkpoint to archive. Defaults to the checkpoint created by "
            "the canonical fine-tune workflow."
        ),
    )
    wosac.add_argument("--split", choices=("validation", "testing"), default="testing")
    wosac.add_argument("--eval-batch-size", type=int, default=8)
    wosac.add_argument("--rollouts", type=int, default=32)
    wosac.add_argument(
        "--expected-scenarios",
        type=int,
        default=None,
        help="Expected archive size; defaults to the reference size for the selected split.",
    )
    wosac.add_argument(
        "--account-name",
        default=os.environ.get("WOSAC_ACCOUNT_NAME", ""),
        help="Waymo account name recorded in the submission archive.",
    )
    wosac.add_argument(
        "--author",
        action="append",
        dest="authors",
        default=[],
        help="Submission author; repeat once for each author.",
    )
    wosac.add_argument(
        "--affiliation",
        default="",
        help="Submitting team or institution recorded in the archive.",
    )
    wosac.add_argument(
        "--description",
        default="Flow-ERD: agent-type-aware flow matching with entropy-regularized distillation.",
    )
    args = parser.parse_args(argv)
    args.checkpoint_uses_self_forced = False
    if args.workflow == "wosac" and args.expected_scenarios is None:
        args.expected_scenarios = 44_920 if args.split == "testing" else 44_097
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.cache_root = args.cache_root.expanduser().resolve()
    if hasattr(args, "checkpoint"):
        args.checkpoint = args.checkpoint.expanduser().resolve()
    if getattr(args, "estimator_checkpoint", None) is not None:
        args.estimator_checkpoint = args.estimator_checkpoint.expanduser().resolve()
    if args.workflow == "wosac":
        args.account_name = args.account_name.strip()
        args.authors = [author.strip() for author in args.authors if author.strip()]
        args.affiliation = args.affiliation.strip()
        if not args.account_name:
            raise SystemExit(
                "Set --account-name or WOSAC_ACCOUNT_NAME before generating an archive."
            )
        if not args.authors:
            raise SystemExit(
                "Set at least one --author before generating a WOSAC archive."
            )
        if not args.affiliation:
            raise SystemExit("Set --affiliation before generating a WOSAC archive.")
    if not args.dry_run and not args.config_only:
        try:
            validate_h100x8_host(detect_gpu_count(), detect_gpu_names())
        except RuntimeError as exc:
            raise SystemExit(f"Hardware check failed: {exc}") from exc
    if args.num_workers < 0:
        raise SystemExit("--num-workers cannot be negative.")
    if hasattr(args, "max_epochs") and args.max_epochs <= 0:
        raise SystemExit("--max-epochs must be positive.")
    if hasattr(args, "train_batch_size") and args.train_batch_size is not None:
        if args.train_batch_size <= 0:
            raise SystemExit("--train-batch-size must be positive.")
    if hasattr(args, "train_fraction") and not 0 < args.train_fraction <= 1:
        raise SystemExit("--train-fraction must be in (0, 1].")
    if hasattr(args, "validate_every") and args.validate_every <= 0:
        raise SystemExit("--validate-every must be positive.")
    if hasattr(args, "eval_batch_size") and args.eval_batch_size <= 0:
        raise SystemExit("--eval-batch-size must be positive.")
    if hasattr(args, "limit_batches") and args.limit_batches <= 0:
        raise SystemExit("--limit-batches must be positive.")
    if hasattr(args, "rollouts") and args.rollouts <= 0:
        raise SystemExit("--rollouts must be positive.")
    if hasattr(args, "rollouts") and args.rollouts % 2:
        raise SystemExit(
            "--rollouts must be even because antithetic sampling is enabled."
        )
    if args.workflow == "wosac" and not args.smoke and args.rollouts != 32:
        raise SystemExit(
            "A full WOSAC archive requires exactly 32 rollouts per scenario."
        )
    if args.workflow == "wosac" and args.expected_scenarios <= 0:
        raise SystemExit("--expected-scenarios must be positive.")
    if not args.skip_preflight:
        try:
            preflight(args)
        except (FileNotFoundError, RuntimeError) as exc:
            raise SystemExit(f"Preflight failed: {exc}") from exc

    if args.workflow in {"evaluate", "wosac"} and args.checkpoint.is_file():
        args.checkpoint_uses_self_forced = _checkpoint_uses_self_forced(args.checkpoint)

    command = BUILDERS[args.workflow](args)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0

    _write_launch_record(args, command)
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("HYDRA_FULL_ERROR", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
    if (
        args.workflow in {"pretrain", "finetune"}
        and not args.smoke
        and not args.config_only
    ):
        checkpoint = _publish_latest_checkpoint(args.task_name)
        print(f"CHECKPOINT={checkpoint}")
    if args.workflow == "wosac" and not args.config_only:
        archive = _find_archive(args.task_name)
        _verify_archive(args, archive)
        print(f"WOSAC_ARCHIVE={archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
