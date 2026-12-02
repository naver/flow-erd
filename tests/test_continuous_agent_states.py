# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import torch

from src.data.continuous_agent_cache import (
    build_context_fine_windows,
    cached_context_features,
)


def test_coarse_agent_states_preserve_real_endpoints_and_segment_validity() -> None:
    pos = torch.arange(2 * 11 * 2, dtype=torch.float32).view(2, 11, 2)
    heading = torch.arange(2 * 11, dtype=torch.float32).view(2, 11)
    valid = torch.ones((2, 11), dtype=torch.bool)
    valid[1, 3] = False

    cache_fields = build_context_fine_windows(
        valid=valid,
        pos=pos,
        heading=heading,
        shift=5,
        context_count=2,
    )
    states = cached_context_features(cache_fields)

    assert states["valid_mask"].tolist() == [[True, True], [False, True]]
    torch.testing.assert_close(states["gt_pos"][0], pos[0, [5, 10]])
    torch.testing.assert_close(states["gt_heading"][0], heading[0, [5, 10]])
    assert torch.equal(states["gt_pos"][1, 0], torch.zeros(2))
    assert states["gt_heading"][1, 0].item() == 0.0
    torch.testing.assert_close(states["gt_pos"][1, 1], pos[1, 10])
