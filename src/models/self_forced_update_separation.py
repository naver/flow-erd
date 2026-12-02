# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from torch import Tensor
import torch.nn as nn
from torch.nn import Parameter


def detach_tensor_tree(value: Any) -> Any:
    """Detach tensors inside a nested container from the autograd graph.

    Args:
        value: A tensor, dict, list, tuple, or any other value.

    Returns:
        Any: The same container structure with only the tensor leaves ``detach()``-ed.

    Notes:
        The generated estimator update must treat values produced by the
        current generator purely as training targets/context. Detaching the
        whole tensor container at the boundary structurally prevents the
        estimator backward pass from reaching back into the online generator
        rollout graph.
    """
    if isinstance(value, Tensor):
        return value.detach()
    if isinstance(value, dict):
        return {key: detach_tensor_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [detach_tensor_tree(item) for item in value]
    if isinstance(value, tuple):
        if hasattr(value, "_fields"):
            return type(value)(*(detach_tensor_tree(item) for item in value))
        return tuple(detach_tensor_tree(item) for item in value)
    return value


def clear_module_gradients(module: nn.Module | None) -> None:
    """Clear all leftover gradients inside a module.

    Args:
        module: PyTorch module whose gradients are cleared. Does nothing if ``None``.

    Returns:
        None.

    Notes:
        PyTorch does not automatically clear each parameter's ``grad`` after an
        optimizer step. In self-forcing DMD the generator update and the
        generated estimator update must not mix, so gradients from the previous
        update are explicitly cleared at the boundary between the two.
    """
    if module is None:
        return
    for parameter in module.parameters():
        parameter.grad = None


@contextmanager
def module_gradients_disabled(*modules: nn.Module | None) -> Iterator[None]:
    """Temporarily disable parameter gradient accumulation for the given modules.

    Args:
        *modules: PyTorch modules to block gradient accumulation for. ``None`` values are skipped.

    Returns:
        Iterator[None]: A context manager for use in a ``with`` statement.

    Notes:
        ``torch.no_grad`` disables all autograd inside the block, which would
        also prevent the generated estimator itself from training. This helper
        only temporarily turns off ``requires_grad`` on the given modules'
        parameters, structurally blocking gradient accumulation into the online
        generator / frozen teacher during the estimator update, and restores
        the original trainable mask when the block ends.
    """
    previous_states: list[tuple[Parameter, bool]] = []
    try:
        for module in modules:
            if module is None:
                continue
            for parameter in module.parameters():
                previous_states.append((parameter, bool(parameter.requires_grad)))
                parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in reversed(previous_states):
            parameter.requires_grad_(requires_grad)


def find_first_gradient_name(module: nn.Module | None) -> str | None:
    """Find the name of the first parameter in a module that still has a gradient.

    Args:
        module: PyTorch module to inspect. ``None`` is treated as having no gradients.

    Returns:
        str | None: Name of the first parameter with a remaining gradient,
        or ``None`` if there is none.

    Notes:
        This checks whether a ``grad`` object exists, not whether its value is
        zero. The model acting as the DMD evaluator must not participate in the
        generator loss backward at all, so even a zero gradient tensor counts
        as a separation failure.
    """
    if module is None:
        return None
    for name, parameter in module.named_parameters():
        if parameter.grad is not None:
            return name
    return None


def assert_no_module_gradients(
    module: nn.Module | None,
    module_name: str,
    stage_name: str,
) -> None:
    """Assert that a module has no gradients during a specific update stage.

    Args:
        module: PyTorch module to check. ``None`` passes trivially.
        module_name: Module name shown in the error message.
        stage_name: Name of the current update stage shown in the error message.

    Returns:
        None.

    Raises:
        RuntimeError: If the module still has gradients.

    Notes:
        Self-forcing DMD has two invariants. During the generator update, the
        target teacher and the generated estimator must not receive gradients.
        Conversely, during the generated estimator update, the generator must
        not receive gradients. This function verifies these invariants at runtime.
    """
    gradient_name = find_first_gradient_name(module)
    if gradient_name is None:
        return
    raise RuntimeError(
        f"Unexpected gradient on {module_name} during {stage_name}: {gradient_name}. "
        "Self-forcing DMD requires generator and generated-estimator updates "
        "to be fully separated."
    )
