# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import pytest

from src.models.self_forced_estimator_warmup import (
    is_self_forced_warmup_zone_step,
    resolve_self_forced_zone_steps,
)


def test_resolve_self_forced_zone_steps_reads_config_and_rejects_negative_value() -> None:
    assert resolve_self_forced_zone_steps(None) == (0, 0)
    assert resolve_self_forced_zone_steps(
        {"warmup_zone_steps": 2, "joint_zone_steps": 3}
    ) == (2, 3)
    with pytest.raises(ValueError):
        resolve_self_forced_zone_steps(
            {"warmup_zone_steps": -1, "joint_zone_steps": 3}
        )


def test_self_forced_warmup_zone_step_cycles_after_joint_zone() -> None:
    assert is_self_forced_warmup_zone_step(
        step=0, warmup_zone_steps=2, joint_zone_steps=3
    )
    assert is_self_forced_warmup_zone_step(
        step=1, warmup_zone_steps=2, joint_zone_steps=3
    )
    assert not is_self_forced_warmup_zone_step(
        step=2, warmup_zone_steps=2, joint_zone_steps=3
    )
    assert not is_self_forced_warmup_zone_step(
        step=4, warmup_zone_steps=2, joint_zone_steps=3
    )
    assert is_self_forced_warmup_zone_step(
        step=5, warmup_zone_steps=2, joint_zone_steps=3
    )
    assert not is_self_forced_warmup_zone_step(
        step=0, warmup_zone_steps=0, joint_zone_steps=3
    )
