# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
#
# Adapted from lightning-hydra-template
# (https://github.com/ashleve/lightning-hydra-template),
# Copyright (c) 2021 ashleve, MIT License (licenses/LIGHTNING_HYDRA_TEMPLATE_LICENSE).

from __future__ import annotations

from typing import Any

from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import OmegaConf

from src.logging.ranked import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

_NO_LOGGER_WARNING = "Logger not found! Skipping hyperparameter logging..."


def _parameter_counts(model: Any) -> tuple[int, int, int]:
    total = trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return total, trainable, total - trainable


def _runtime_objects(object_dict: dict[str, Any]) -> tuple[Any, Any, Any]:
    return (
        OmegaConf.to_container(object_dict["cfg"]),
        object_dict["model"],
        object_dict["trainer"],
    )


@rank_zero_only
def log_hyperparameters(object_dict: dict[str, Any]) -> None:
    """Send the reproducibility-relevant configuration to every logger."""

    cfg, model, trainer = _runtime_objects(object_dict)
    if not trainer.logger:
        log.warning(_NO_LOGGER_WARNING)
        return

    total, trainable, non_trainable = _parameter_counts(model)
    hparams = {
        "model": cfg["model"],
        "model/params/total": total,
        "model/params/trainable": trainable,
        "model/params/non_trainable": non_trainable,
        "data": cfg["data"],
        "trainer": cfg["trainer"],
        "callbacks": cfg.get("callbacks"),
        "extras": cfg.get("extras"),
        "task_name": cfg.get("task_name"),
        "ckpt_path": cfg.get("ckpt_path"),
        "seed": cfg.get("seed"),
    }
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)
