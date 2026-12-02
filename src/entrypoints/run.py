# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# Derived from CAT-K (https://github.com/NVlabs/catk),
# NVIDIA Source Code License for CAT-K (licenses/NVIDIA_CATK_LICENSE):
# research or evaluation purposes only.
# Original CAT-K notice:
# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Command-line entry point for every Flow-ERD run.

A single module covers the five things a user can ask for -- ``fit``,
``finetune``, ``road_finetune``, ``validate`` and ``test`` -- because they all
share the same setup path: the same datamodule, the same model, the same
callbacks, loggers and Trainer. Only the final step differs, so the action is a
lookup in ``_ACTIONS`` rather than a chain of branches that each rebuild the
same objects.

Two things here are settled in code rather than in a configuration file. The
thread-count and allocator defaults are written into the environment before
torch or TensorFlow are imported, because those libraries read them at import
time and ignore later changes; ``setdefault`` means a value the caller already
exported still wins. And the distributed execution policy is fixed inside
``_build_trainer``, so a published run cannot be quietly reconfigured into
something the reported numbers were never measured with.
"""

import os
from datetime import timedelta
from typing import Any, Callable, Sequence

# torch, TensorFlow and the BLAS backends read these while they are being
# imported, so they have to be set before the import block below. setdefault,
# not assignment, so that a caller who exports a different value keeps it.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import hydra
import torch
import wandb
from lightning.pytorch import (
    Callback,
    LightningDataModule,
    LightningModule,
    Trainer,
    seed_everything,
)
from lightning.pytorch.loggers import Logger
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import DictConfig, open_dict

from src.config import instantiate_callbacks, instantiate_loggers
from src.logging import RankedLogger, log_hyperparameters, print_config_tree
from src.road import run_road_finetune

log = RankedLogger(__name__, rank_zero_only=True)

# Process-wide and independent of the composed config, so they belong here
# rather than inside the entry point.
torch.set_float32_matmul_precision("high")
torch.set_printoptions(precision=3)

# Recorded in the environment, which the dataloader worker processes inherit.
# Nothing in this repository reads it back. It is kept rather than deleted
# because removing it would change what a worker process sees, and this module
# was rewritten to change no behaviour.
_DATA_WORKERS_ENV = "FLOW_ERD_DATA_WORKERS"

# Auxiliary weights that only a self-forced run carries. They are stored under
# these names at the top level of a checkpoint, or nested under a submodule.
_SELF_FORCED_AUXILIARY_NAMES = (
    "self_forced_target_teacher",
    "self_forced_generated_estimator",
)


def _configure_validation_determinism(cfg: DictConfig) -> None:
    """Make evaluation runs repeatable without paying for full determinism.

    Fixed cuDNN algorithm selection is enough to reproduce a score. Forcing
    deterministic kernels everywhere is not, because several operators in the
    rollout have no deterministic implementation and would simply raise.
    """

    if cfg.action not in {"validate", "test"}:
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(False)

    cfg.trainer.deterministic = False


def _format_key_list(keys: Sequence[str], max_items: int = 20) -> str:
    """Join key names for an error message, truncating very long lists."""

    shown = list(keys[:max_items])
    suffix = "" if len(keys) <= max_items else f", ... (+{len(keys) - max_items} more)"
    return ", ".join(shown) + suffix


def _is_self_forced_enabled(cfg: DictConfig) -> bool:
    """Report whether this run trains with the self-forced objective."""

    model_cfg = cfg.get("model")
    model_config = model_cfg.get("model_config") if model_cfg else None
    self_forced_cfg = model_config.get("self_forced") if model_config else None
    return bool(self_forced_cfg and self_forced_cfg.get("enabled", False))


def _load_lightning_checkpoint(ckpt_path: str) -> dict[str, Any]:
    """Load a checkpoint file and reject anything that is not a Lightning one."""

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(
            "ckpt_path must point to a Lightning checkpoint dictionary containing "
            f"a 'state_dict' entry, got {ckpt_path!r}."
        )
    if not isinstance(checkpoint["state_dict"], dict):
        raise ValueError(
            "ckpt_path must point to a Lightning checkpoint whose 'state_dict' is "
            f"a mapping, got {type(checkpoint['state_dict']).__name__} "
            f"from {ckpt_path!r}."
        )
    return checkpoint


def _is_self_forced_auxiliary_key(key: str) -> bool:
    """True for a state-dict key that belongs to the self-forced auxiliaries."""

    return any(
        key.startswith(f"{name}.") or f".{name}." in key
        for name in _SELF_FORCED_AUXILIARY_NAMES
    )


def _validate_finetune_loaded_trainable_params(
    model: LightningModule,
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
    *,
    allow_missing_self_forced_auxiliary: bool = False,
) -> None:
    """Refuse to fine-tune when the checkpoint left trainable weights random.

    Weight-only loading uses ``strict=False`` so that a changed head or an added
    buffer does not block the run. The cost of that tolerance is that a genuinely
    wrong checkpoint would also load, and the run would silently train from noise.
    Anything missing that is both trainable and not a self-forced auxiliary is
    therefore an error rather than a warning.
    """

    trainable_param_names = {
        name for name, param in model.named_parameters() if param.requires_grad
    }
    missing_trainable = sorted(set(missing_keys) & trainable_param_names)
    if allow_missing_self_forced_auxiliary:
        missing_trainable = [
            key for key in missing_trainable if not _is_self_forced_auxiliary_key(key)
        ]
    if missing_trainable:
        raise RuntimeError(
            "action=finetune loaded the checkpoint with strict=False, but the checkpoint "
            "is missing parameter(s) that are trainable in this fine-tuning run. "
            "Starting would leave those trainable weights randomly initialized. "
            f"Missing trainable key(s): {_format_key_list(missing_trainable)}"
        )

    non_aux_missing = (
        [key for key in missing_keys if not _is_self_forced_auxiliary_key(str(key))]
        if allow_missing_self_forced_auxiliary
        else list(missing_keys)
    )
    if non_aux_missing:
        log.warning(
            "Ignoring non-trainable missing checkpoint key(s) during finetune load: "
            f"{_format_key_list(non_aux_missing)}"
        )
    if unexpected_keys:
        log.warning(
            "Ignoring unexpected checkpoint key(s) during finetune load: "
            f"{_format_key_list(list(unexpected_keys))}"
        )


def _checkpoint_has_self_forced_auxiliary_state(checkpoint: dict[str, Any]) -> bool:
    """True when the checkpoint carries the self-forced auxiliary weights."""

    state_dict = checkpoint.get("state_dict", {})
    if not isinstance(state_dict, dict):
        return False
    return any(_is_self_forced_auxiliary_key(str(key)) for key in state_dict)


def _validate_self_forced_checkpoint_action(
    cfg: DictConfig,
    checkpoint: dict[str, Any],
) -> None:
    """Catch the two ways a self-forced run can be resumed from the wrong action.

    A self-forced checkpoint holds the frozen teacher and the generated-sample
    estimator alongside the generator. Loading it weight-only would drop both and
    restart the estimator from scratch; starting a first self-forced run as a full
    resume would instead expect state that a pretrained generator never had.
    """

    if not _is_self_forced_enabled(cfg):
        return

    has_aux_state = _checkpoint_has_self_forced_auxiliary_state(checkpoint)
    if cfg.action == "finetune" and has_aux_state:
        raise ValueError(
            "ckpt_path looks like a self-forced training checkpoint because it contains "
            "'self_forced_target_teacher' or 'self_forced_generated_estimator' state. "
            "Do not load it with action=finetune, which starts a new weight-only run and "
            "can discard the resume semantics of F_rho/F_psi. Use action=fit with the "
            "self-forced checkpoint to perform a full Lightning resume."
        )
    if cfg.action == "fit" and cfg.get("ckpt_path") and not has_aux_state:
        raise ValueError(
            "self-forced action=fit expects a self-forced checkpoint containing "
            "'self_forced_target_teacher' and 'self_forced_generated_estimator' state. "
            "The provided ckpt_path does not look like a self-forced resume checkpoint. "
            "Use action=finetune for the first self-forced run from a pretrained "
            "Generator checkpoint."
        )


def _apply_submission_overrides(cfg: DictConfig) -> None:
    """Copy a command-line submission description into the model config."""

    submission_override_cfg = cfg.get("submission")
    if not submission_override_cfg:
        return

    description = submission_override_cfg.get("description")
    if description in (None, ""):
        return

    model_cfg = cfg.get("model")
    model_config = model_cfg.get("model_config") if model_cfg else None
    sim_agents_submission = (
        model_config.get("sim_agents_submission") if model_config else None
    )
    if not sim_agents_submission:
        raise ValueError(
            "submission.description was provided, but model.model_config.sim_agents_submission "
            "is not configured."
        )

    with open_dict(sim_agents_submission):
        sim_agents_submission.description = str(description)


def _configure_wandb_checkpoint_upload(cfg: DictConfig) -> None:
    """Stop W&B from queueing checkpoint uploads that can never be sent.

    With ``log_model`` left on in offline or disabled mode the run still copies
    every checkpoint into the artifact staging directory, which costs disk and
    time for files nothing will ever upload.
    """

    logger_cfg = cfg.get("logger")
    if not logger_cfg:
        return

    wandb_cfg = logger_cfg.get("wandb")
    if not wandb_cfg or wandb_cfg.get("log_model") in (False, None):
        return

    wandb_mode = os.getenv("WANDB_MODE", "").strip().lower()
    wandb_disabled = os.getenv("WANDB_DISABLED", "").strip().lower()
    is_offline = bool(wandb_cfg.get("offline")) or wandb_mode in {
        "offline",
        "dryrun",
        "disabled",
    }
    is_disabled = wandb_disabled in {"true", "1", "yes"}
    if not is_offline and not is_disabled:
        return

    with open_dict(wandb_cfg):
        wandb_cfg.log_model = False

    log.warning(
        "Disabled W&B checkpoint artifact upload because W&B is configured for "
        "offline/disabled mode."
    )


def _configure_checkpoint_monitor(cfg: DictConfig, model: LightningModule) -> None:
    """Point the checkpoint callback at the best quantity this model reports.

    Which quantity that is depends on how the model was configured, so it cannot
    be written into the YAML file: a closed-loop run ranks by the simulation
    score and keeps the maximum, an open-loop run ranks by displacement error and
    keeps the minimum, and a run that validates neither falls back to the
    training loss.

    A monitor named in the config that is none of those three is kept. The
    direction is not: ``mode`` is always set from the quantity chosen here, so a
    ``mode`` written in the config does not survive. That is deliberate -- the
    direction belongs to the quantity -- but it means a custom monitor has to
    want the same direction as the model's own.
    """

    callbacks_cfg = cfg.get("callbacks")
    if not callbacks_cfg:
        return

    checkpoint_cfg = callbacks_cfg.get("model_checkpoint")
    if not checkpoint_cfg:
        return

    closed_loop_metric = getattr(model, "closed_loop_metric_name", None)
    open_metric_names = getattr(model, "open_metric_names", {})
    open_ade_metric = open_metric_names.get("ade")

    if closed_loop_metric:
        desired_monitor = closed_loop_metric
        desired_mode = "max"
    elif getattr(model, "val_open_loop", False) and open_ade_metric:
        desired_monitor = f"val_open/{open_ade_metric}"
        desired_mode = "min"
    else:
        desired_monitor = "train/loss"
        desired_mode = "min"

    configured_monitor = checkpoint_cfg.get("monitor")
    should_override_monitor = (
        configured_monitor is None
        or configured_monitor == closed_loop_metric
        or str(configured_monitor).startswith("val_open/ADE")
        or configured_monitor == "train/loss"
    )

    with open_dict(checkpoint_cfg):
        if should_override_monitor:
            checkpoint_cfg.monitor = desired_monitor
        checkpoint_cfg.mode = desired_mode

    log.info(
        "Configured checkpoint monitor: "
        f"monitor={checkpoint_cfg.monitor}, mode={checkpoint_cfg.mode}"
    )


def _configure_flow_target_sidecar_preload(
    cfg: DictConfig,
    datamodule: LightningDataModule,
    model: LightningModule,
) -> None:
    """Bind mandatory training sidecars to the canonical cache-relative path."""

    token_processor = getattr(model, "token_processor", None)
    if token_processor is None:
        raise RuntimeError("Model does not expose the required Flow token processor.")
    configure_processor = getattr(
        token_processor, "configure_flow_target_sidecar", None
    )
    if configure_processor is None:
        raise RuntimeError("Flow token processor does not support mandatory sidecars.")

    sidecar_root = str(configure_processor(cfg.paths.cache_root))
    configure_preload = getattr(datamodule, "configure_train_flow_target_sidecar", None)
    if configure_preload is None:
        raise RuntimeError(
            "Datamodule does not support mandatory Flow target sidecar preloading."
        )
    configure_preload(sidecar_root)
    log.info(f"Enabled mandatory Flow target sidecars: root={sidecar_root}")


def _seed_run(cfg: DictConfig) -> None:
    """Seed every random source, dataloader worker processes included."""

    if cfg.get("seed"):
        seed_everything(cfg.seed, workers=True)


def _check_requested_gpus_are_visible(cfg: DictConfig) -> None:
    """Fail now, rather than mid-run, when the requested GPUs are not there.

    A short GPU count otherwise surfaces much later as a distributed rendezvous
    that never completes, which is far harder to read than this message.
    """

    if cfg.trainer.get("accelerator") != "gpu":
        return

    requested_devices = cfg.trainer.get("devices")
    if not isinstance(requested_devices, int) or requested_devices <= 0:
        return

    visible_cuda_devices = torch.cuda.device_count()
    if visible_cuda_devices < requested_devices:
        raise ValueError(
            f"Requested {requested_devices} GPU(s), but only {visible_cuda_devices} "
            "CUDA device(s) are visible. Check CUDA_VISIBLE_DEVICES and trainer.devices."
        )


def _build_datamodule(cfg: DictConfig) -> LightningDataModule:
    """Create the datamodule, and record its worker count in the environment."""

    log.info(f"Building the datamodule described by {cfg.data._target_}")
    datamodule: LightningDataModule = hydra.utils.instantiate(
        cfg.data,
        cache_root=str(cfg.paths.cache_root),
    )
    if hasattr(datamodule, "num_workers"):
        os.environ[_DATA_WORKERS_ENV] = str(int(getattr(datamodule, "num_workers")))
    return datamodule


def _build_model(cfg: DictConfig, *, self_forced_enabled: bool) -> LightningModule:
    """Create the LightningModule and tell it who clips its gradients.

    A self-forced run switches Lightning to manual optimization, where Lightning
    no longer applies ``gradient_clip_val`` and the model clips inside its own
    optimizer step. Passing the threshold to the model here keeps that single
    number in one place in the config, whichever of the two paths applies it.
    """

    log.info(f"Building the model described by {cfg.model._target_}")
    manual_gradient_clip_val = (
        cfg.trainer.get("gradient_clip_val") if self_forced_enabled else None
    )
    return hydra.utils.instantiate(
        cfg.model,
        _recursive_=False,
        manual_gradient_clip_val=manual_gradient_clip_val,
    )


def _build_callbacks(cfg: DictConfig) -> list[Callback]:
    """Create the Trainer callbacks from the composed config."""

    log.info("Building the Trainer callbacks.")
    return instantiate_callbacks(cfg.get("callbacks"))


def _build_loggers(cfg: DictConfig) -> list[Logger]:
    """Create the experiment loggers from the composed config."""

    log.info("Building the experiment loggers.")
    return instantiate_loggers(cfg.get("logger"))


def _build_trainer(
    cfg: DictConfig,
    *,
    callbacks: list[Callback],
    logger: list[Logger],
    self_forced_enabled: bool,
) -> Trainer:
    """Create the Trainer under the one execution policy this release supports.

    Everything passed here as a keyword argument overrides the YAML file on
    purpose. The published results come from a single eight-GPU configuration,
    and a run that silently used a different sampler, a different sanity-check
    count or a different clipping owner would not be comparable to them.
    """

    log.info(f"Building the trainer described by {cfg.trainer._target_}")
    strategy = DDPStrategy(
        find_unused_parameters=self_forced_enabled,
        gradient_as_bucket_view=True,
        timeout=timedelta(seconds=14_400),
    )
    return hydra.utils.instantiate(
        cfg.trainer,
        strategy=strategy,
        callbacks=callbacks,
        logger=logger,
        num_sanity_val_steps=0,
        use_distributed_sampler=False,
        sync_batchnorm=False,
        limit_train_batches=1.0,
        limit_test_batches=1.0,
        log_every_n_steps=1,
        gradient_clip_val=(
            None if self_forced_enabled else cfg.trainer.get("gradient_clip_val")
        ),
    )


def _publish_hyperparameters(
    cfg: DictConfig,
    *,
    datamodule: LightningDataModule,
    model: LightningModule,
    callbacks: list[Callback],
    logger: list[Logger],
    trainer: Trainer,
) -> None:
    """Send the composed config and the parameter counts to every logger."""

    log.info("Publishing the hyperparameters of this run.")
    log_hyperparameters(
        {
            "cfg": cfg,
            "model": model,
            "datamodule": datamodule,
            "trainer": trainer,
            "callbacks": callbacks,
            "logger": logger,
        }
    )


def _require_checkpoint(cfg: DictConfig, action: str) -> dict[str, Any]:
    """Load the checkpoint that an action cannot start without."""

    ckpt_path = cfg.get("ckpt_path")
    if not ckpt_path:
        raise ValueError(
            f"action={action} requires ckpt_path for weight-only initialization."
        )
    return _load_lightning_checkpoint(str(ckpt_path))


def _load_weights_only(
    cfg: DictConfig,
    model: LightningModule,
    checkpoint: dict[str, Any],
) -> None:
    """Copy the checkpoint weights into the model and check what did not arrive."""

    load_result = model.load_state_dict(checkpoint["state_dict"], strict=False)
    _validate_finetune_loaded_trainable_params(
        model=model,
        missing_keys=load_result.missing_keys,
        unexpected_keys=load_result.unexpected_keys,
        allow_missing_self_forced_auxiliary=_is_self_forced_enabled(cfg),
    )


def _run_fit(
    cfg: DictConfig,
    *,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
) -> None:
    """Train, resuming the optimizer, scheduler and epoch counter if asked to."""

    ckpt_path = cfg.get("ckpt_path")
    if ckpt_path and _is_self_forced_enabled(cfg):
        _validate_self_forced_checkpoint_action(
            cfg, _load_lightning_checkpoint(str(ckpt_path))
        )
    log.info("Starting training.")
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=ckpt_path)


def _run_finetune(
    cfg: DictConfig,
    *,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
) -> None:
    """Start a fresh run from the weights of an existing checkpoint."""

    checkpoint = _require_checkpoint(cfg, "finetune")
    _validate_self_forced_checkpoint_action(cfg, checkpoint)
    log.info("Starting fine-tuning.")
    _load_weights_only(cfg, model, checkpoint)
    trainer.fit(model=model, datamodule=datamodule)


def _run_road_finetune(
    cfg: DictConfig,
    *,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
) -> None:
    """Start the RoaD stage from the weights of an existing checkpoint."""

    checkpoint = _require_checkpoint(cfg, "road_finetune")
    _validate_self_forced_checkpoint_action(cfg, checkpoint)
    log.info("Starting RoaD fine-tuning.")
    _load_weights_only(cfg, model, checkpoint)
    run_road_finetune(
        cfg=cfg,
        datamodule=datamodule,
        model=model,
        trainer=trainer,
    )


def _run_validate(
    cfg: DictConfig,
    *,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
) -> None:
    """Score the validation split."""

    log.info("Starting validation.")
    ckpt_path = cfg.get("ckpt_path")
    trainer.validate(model=model, datamodule=datamodule, ckpt_path=ckpt_path)


def _run_test(
    cfg: DictConfig,
    *,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
) -> None:
    """Score the test split."""

    log.info("Starting testing.")
    ckpt_path = cfg.get("ckpt_path")
    trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)


_ACTIONS: dict[str, Callable[..., None]] = {
    "fit": _run_fit,
    "finetune": _run_finetune,
    "road_finetune": _run_road_finetune,
    "validate": _run_validate,
    "test": _run_test,
}


def _dispatch_action(
    cfg: DictConfig,
    *,
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
) -> None:
    """Carry out the one action this run was asked for."""

    log.info(f"Checkpoint for this run: ckpt_path={cfg.ckpt_path}")
    handler = _ACTIONS.get(str(cfg.action))
    if handler is None:
        raise ValueError(
            f"Unknown action {cfg.action!r}. "
            f"Choose one of: {', '.join(sorted(_ACTIONS))}."
        )
    handler(cfg, trainer=trainer, model=model, datamodule=datamodule)


def run(cfg: DictConfig) -> None:
    """Build everything the composed config describes, then carry out the action.

    The order below is not free. The checkpoint monitor is chosen before the
    callbacks are built, and the W&B upload setting before the loggers are built,
    because both rewrite the config that those constructors then read.
    """

    _configure_validation_determinism(cfg)
    _seed_run(cfg)
    _check_requested_gpus_are_visible(cfg)

    datamodule = _build_datamodule(cfg)
    self_forced_enabled = _is_self_forced_enabled(cfg)
    model = _build_model(cfg, self_forced_enabled=self_forced_enabled)
    _configure_flow_target_sidecar_preload(cfg, datamodule, model)

    _configure_checkpoint_monitor(cfg, model)
    callbacks = _build_callbacks(cfg)

    _configure_wandb_checkpoint_upload(cfg)
    logger = _build_loggers(cfg)

    trainer = _build_trainer(
        cfg,
        callbacks=callbacks,
        logger=logger,
        self_forced_enabled=self_forced_enabled,
    )

    _publish_hyperparameters(
        cfg,
        datamodule=datamodule,
        model=model,
        callbacks=callbacks,
        logger=logger,
        trainer=trainer,
    )
    _dispatch_action(cfg, trainer=trainer, model=model, datamodule=datamodule)


def _print_composed_config(cfg: DictConfig) -> None:
    """Show the fully resolved config, and keep a copy next to the outputs."""

    log.info("Rendering the resolved configuration.")
    print_config_tree(cfg, resolve=True, save_to_file=True)


@hydra.main(version_base=None, config_path="../../configs/", config_name="run.yaml")
def main(cfg: DictConfig) -> None:
    """Compose the configuration and hand it to :func:`run`."""

    try:
        _apply_submission_overrides(cfg)
        _print_composed_config(cfg)
        run(cfg)
    finally:
        log.info("Closing the W&B run.")
        wandb.finish()
    log.info(f"Run artifacts were written under {cfg.paths.output_dir}.")


if __name__ == "__main__":
    main()
    log.info("run.py DONE!!!")
