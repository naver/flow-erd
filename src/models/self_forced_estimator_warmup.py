# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations


def _get_config_value(config: object | None, key: str, default: object) -> object:
    """Safely read a value from a config object.

    Args:
        config: OmegaConf DictConfig, dict, plain object, or ``None``.
        key: Name of the config entry to read.
        default: Value used when the entry is missing.

    Returns:
        object: The value read from the config, or ``default`` if absent.
    """
    if config is None:
        return default

    getter = getattr(config, "get", None)
    if callable(getter):
        value = getter(key, default)
    elif isinstance(config, dict):
        value = config.get(key, default)
    else:
        value = getattr(config, key, default)
    return default if value is None else value


def resolve_self_forced_zone_steps(config: object | None) -> tuple[int, int]:
    """Resolve the step lengths of the repeating warmup/joint zone schedule.

    If either value is <= 0, the zone schedule is disabled.
    """
    warmup_zone_steps = int(_get_config_value(config, "warmup_zone_steps", 0))
    joint_zone_steps = int(_get_config_value(config, "joint_zone_steps", 0))
    if warmup_zone_steps < 0 or joint_zone_steps < 0:
        raise ValueError(
            "self_forced.warmup_zone_steps / joint_zone_steps must be non-negative, "
            f"got warmup={warmup_zone_steps}, joint={joint_zone_steps}."
        )
    return warmup_zone_steps, joint_zone_steps


def is_self_forced_warmup_zone_step(
    *,
    step: int,
    warmup_zone_steps: int,
    joint_zone_steps: int,
) -> bool:
    """Decide whether the current step falls in the warmup zone of the repeating zone schedule."""
    warmup = int(warmup_zone_steps)
    joint = int(joint_zone_steps)
    if warmup <= 0 or joint <= 0:
        return False
    cycle = warmup + joint
    return (int(step) % cycle) < warmup
