# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Verifies build_clean_dmd_direction's full (time+channel) normalizer and dead-channel masking."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.models.self_forced_dmd_guidance import (
    build_clean_dmd_direction,
    resolve_self_forced_entropy_beta,
)


def test_full_normalizer_uses_single_agentwise_scalar_over_time_and_channel() -> None:
    # When the committed/target gap differs per channel, the full normalizer uses the
    # mean over time+channel, so all channels are divided by the same per-agent scalar
    # (matches the original DMD mean(dim=[1..])).
    committed = torch.zeros(1, 2, 3)
    target = torch.tensor([[[1.0, 3.0, 5.0], [1.0, 3.0, 5.0]]])  # channel mean of |gap| = (1+3+5)/3 = 3
    generated = torch.zeros(1, 2, 3)

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target,
        generated_clean_norm=generated,
        normalizer_eps=1.0e-6,
        channel_mask=None,
    )

    # dir = (target - generated) / 3.0
    expected = target / 3.0
    assert torch.allclose(direction, expected, atol=1e-5)


def test_dead_channel_excluded_from_direction_and_normalizer() -> None:
    # Masking ch1 (dn) as a dead channel requires (1) direction[...,1]==0, and
    # (2) ch1's gap excluded from the normalizer mean (as if the tensor never existed).
    committed = torch.zeros(1, 1, 3)
    # ch0,ch2 gap=2, ch1 gap=100 (dead channel; must not pollute the normalizer)
    target = torch.tensor([[[2.0, 100.0, 2.0]]])
    generated = torch.zeros(1, 1, 3)
    channel_mask = torch.tensor([[[1.0, 0.0, 1.0]]])  # ch1 dead

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target,
        generated_clean_norm=generated,
        normalizer_eps=1.0e-6,
        channel_mask=channel_mask,
    )

    # Dead-channel direction is exactly 0
    assert direction[0, 0, 1].abs().item() == 0.0
    # Normalizer averages only valid channels = (2 + 2) / 2 = 2.0 -> dir = 2/2 = 1.0
    assert torch.allclose(direction[0, 0, 0], torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(direction[0, 0, 2], torch.tensor(1.0), atol=1e-5)


def test_dead_channel_does_not_inflate_or_deflate_valid_channels() -> None:
    # A dead channel's large gap leaking into the normalizer would shrink valid-channel dirs.
    # With proper masking, valid-channel dirs must be independent of the mask's presence.
    committed = torch.zeros(2, 3, 3)
    target = torch.randn(2, 3, 3)
    target[..., 1] = 50.0  # make ch1 abnormally large
    generated = torch.zeros(2, 3, 3)

    mask = torch.ones(2, 1, 3)
    mask[..., 1] = 0.0

    masked = build_clean_dmd_direction(
        committed, target, generated,
        normalizer_eps=1.0e-6, channel_mask=mask,
    )
    # Reference computed directly from valid channels (ch0,ch2) only, with ch1 removed
    abs_gap = (committed - target).abs()
    denom = (abs_gap[..., 0] + abs_gap[..., 2]).sum(dim=1, keepdim=True) / (2 * 3)
    expected_ch0 = target[..., 0] / denom.clamp_min(1e-6)

    assert torch.allclose(masked[..., 0], expected_ch0, atol=1e-4)
    assert torch.all(masked[..., 1] == 0.0)


def test_entropy_beta_one_recovers_plain_clean_dmd_without_noisy_path() -> None:
    committed = torch.zeros(1, 1, 2)
    target = torch.tensor([[[4.0, -2.0]]])
    generated = torch.tensor([[[1.5, 0.5]]])

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target,
        generated_clean_norm=generated,
        entropy_beta=1.0,
    )

    stable_scale = (committed - target).abs().mean()
    assert torch.allclose(direction, (target - generated) / stable_scale)


def test_entropy_beta_tempers_real_clean_estimate_with_noisy_over_tau_prior() -> None:
    committed = torch.zeros(1, 1, 1)
    target = torch.tensor([[[10.0]]])
    generated = torch.tensor([[[1.0]]])
    noisy = torch.tensor([[[8.0]]])
    tau = torch.tensor([0.5])

    direction = build_clean_dmd_direction(
        committed_path_norm=committed,
        target_clean_norm=target,
        generated_clean_norm=generated,
        noisy_path_norm=noisy,
        tau=tau,
        entropy_beta=0.25,
    )

    stable_scale = (committed - target).abs().mean()
    expected = (0.25 * target + 0.75 * (noisy / 0.5) - generated) / stable_scale
    assert torch.allclose(direction, expected)


def test_entropy_beta_requires_noisy_path_and_tau_below_one() -> None:
    committed = torch.zeros(1, 1, 1)
    target = torch.ones(1, 1, 1)
    generated = torch.zeros(1, 1, 1)

    with pytest.raises(ValueError, match="noisy_path_norm and tau"):
        build_clean_dmd_direction(
            committed_path_norm=committed,
            target_clean_norm=target,
            generated_clean_norm=generated,
            entropy_beta=0.9,
        )


def test_resolve_self_forced_entropy_beta_reads_new_key_and_dmd_beta_alias() -> None:
    assert resolve_self_forced_entropy_beta(None) == 1.0
    assert resolve_self_forced_entropy_beta(SimpleNamespace(entropy_beta=0.7)) == 0.7
    assert resolve_self_forced_entropy_beta(SimpleNamespace(dmd_beta=0.8)) == 0.8
    assert resolve_self_forced_entropy_beta(SimpleNamespace(beta=0.9)) == 0.9
    assert resolve_self_forced_entropy_beta({"beta": 0.6}) == 0.6


@pytest.mark.parametrize("beta", [0.0, -0.1, 1.01])
def test_resolve_self_forced_entropy_beta_rejects_values_outside_open_zero_closed_one(
    beta: float,
) -> None:
    with pytest.raises(ValueError, match="self_forced.entropy_beta"):
        resolve_self_forced_entropy_beta(SimpleNamespace(entropy_beta=beta))
