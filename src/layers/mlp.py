# Source: https://github.com/rainmaker22/SMART/tree/0a312f3dca404b97d9e6a84a26839da9bed88956
# Copyright SMART authors, Apache License 2.0 (licenses/SMART_LICENSE)
# Modified by NAVER LABS Corp.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn as nn

from src.common.weight_init import weight_init


class MLPLayer(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super(MLPLayer, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.apply(weight_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)
