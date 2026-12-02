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

import hydra
from lightning import Callback
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

from src.logging.ranked import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def _instantiate_group(
    config: DictConfig,
    *,
    kind: str,
    empty_warning: str,
    invalid_error: str,
) -> list[Any]:
    if not config:
        log.warning(empty_warning)
        return []
    if not isinstance(config, DictConfig):
        raise TypeError(invalid_error)

    instances = []
    for entry in config.values():
        if not isinstance(entry, DictConfig) or "_target_" not in entry:
            continue
        log.info(f"Instantiating {kind} <{entry._target_}>")
        instances.append(hydra.utils.instantiate(entry))
    return instances


def instantiate_callbacks(callbacks_cfg: DictConfig) -> list[Callback]:
    """Build configured Lightning callbacks in declaration order."""

    return _instantiate_group(
        callbacks_cfg,
        kind="callback",
        empty_warning="No callback configs found! Skipping..",
        invalid_error="Callbacks config must be a DictConfig!",
    )


def instantiate_loggers(logger_cfg: DictConfig) -> list[Logger]:
    """Build configured Lightning loggers in declaration order."""

    return _instantiate_group(
        logger_cfg,
        kind="logger",
        empty_warning="No logger configs found! Skipping...",
        invalid_error="Logger config must be a DictConfig!",
    )
