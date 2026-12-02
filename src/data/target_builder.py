# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

from typing import Any

from torch_geometric.data import HeteroData
from torch_geometric.transforms import BaseTransform


class WaymoTargetBuilderVal(BaseTransform):
    """Convert a cached WOMD sample into PyG's heterogeneous container."""

    def forward(self, data: Any) -> HeteroData:
        return HeteroData(_mapping=data)
