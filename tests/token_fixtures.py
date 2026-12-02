# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import pickle
from pathlib import Path

import torch


def write_toy_map_token_file(tmp_path: Path) -> str:
    """Create a tiny map-token vocabulary for unit tests.

    The repository does not bundle the full training token artifacts, so
    tests that exercise token-processor logic use deterministic toy files.
    """

    map_path = tmp_path / "toy_map_tokens.pkl"
    map_tokens = {
        "traj_src": torch.zeros((4, 11, 2), dtype=torch.float32).numpy(),
    }

    with map_path.open("wb") as handle:
        pickle.dump(map_tokens, handle)
    return map_path.as_posix()
