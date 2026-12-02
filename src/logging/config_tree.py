# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
#
# Adapted from lightning-hydra-template
# (https://github.com/ashleve/lightning-hydra-template),
# Copyright (c) 2021 ashleve, MIT License (licenses/LIGHTNING_HYDRA_TEMPLATE_LICENSE).

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf
from rich import print as rich_print
from rich.syntax import Syntax
from rich.tree import Tree

from src.logging.ranked import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

_DEFAULT_PRINT_ORDER = (
    "data",
    "model",
    "callbacks",
    "logger",
    "trainer",
    "paths",
    "extras",
)


def _ordered_sections(cfg: DictConfig, preferred: Sequence[str]) -> list[str]:
    sections = []
    for name in preferred:
        if name in cfg:
            sections.append(name)
        else:
            log.warning(
                f"Field '{name}' not found in config. Skipping '{name}' config printing..."
            )
    sections.extend(name for name in cfg if name not in sections)
    return sections


@rank_zero_only
def print_config_tree(
    cfg: DictConfig,
    print_order: Sequence[str] = _DEFAULT_PRINT_ORDER,
    resolve: bool = False,
    save_to_file: bool = False,
) -> None:
    """Render the Hydra configuration in a stable, readable order."""

    tree = Tree("CONFIG", style="dim", guide_style="dim")
    for name in _ordered_sections(cfg, print_order):
        value = cfg[name]
        content = (
            OmegaConf.to_yaml(value, resolve=resolve)
            if isinstance(value, DictConfig)
            else str(value)
        )
        tree.add(name, style="dim", guide_style="dim").add(Syntax(content, "yaml"))

    rich_print(tree)
    if save_to_file:
        output_path = Path(cfg.paths.output_dir, "config_tree.log")
        with output_path.open("w", encoding="utf-8") as stream:
            rich_print(tree, file=stream)
