# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import inspect

import torch

from src.models.flow_local_decoder import FlowODE


def test_flow_ode_is_fixed_to_euler_and_matches_the_reference_update() -> None:
    ode = FlowODE()
    steps = 7
    x_init = torch.arange(60, dtype=torch.float64).reshape(1, 20, 3) / 60.0

    def model_fn(x_t: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return 0.125 * x_t + tau[:, None, None] * 0.25

    actual = ode.generate(x_init=x_init, model_fn=model_fn, steps=steps)

    expected = x_init
    dt = (1.0 - ode.eps) / steps
    for step in range(steps):
        tau = expected.new_full((expected.shape[0],), ode.eps + step * dt)
        expected = expected + dt * model_fn(expected, tau)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert ode.eps == 1.0e-3
    assert "eps" not in inspect.signature(FlowODE).parameters
    assert "method" not in inspect.signature(FlowODE.generate).parameters
