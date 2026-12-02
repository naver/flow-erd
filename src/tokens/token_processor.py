# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# Derived from CAT-K (https://github.com/NVlabs/catk),
# NVIDIA Source Code License for CAT-K (licenses/NVIDIA_CATK_LICENSE):
# research or evaluation purposes only.
# Original CAT-K notice:
# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Turn a cached scenario into the two inputs the model actually reads.

The map becomes a sequence of vocabulary entries. Road geometry is cut into
short polylines during preprocessing, and each one is replaced here by the index
of the closest entry in a fixed vocabulary of shapes, so the encoder embeds a
token rather than raw coordinates. Closest is decided in each polyline's own
frame, which is what makes the vocabulary orientation-independent: the same
curve is the same token wherever it sits on the map and whichever way it points.

Agents stay continuous. Their positions and headings are cleaned and stretched
back to the previous token boundary, so that a history window always begins on
one, and are handed on as real values.

Both halves are read-only with respect to the input, and neither is trained,
which is why the whole module runs without gradients.
"""

import os
import pickle
from typing import Dict, Tuple

import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from src.common.rollout import transform_to_local
from src.data.continuous_agent_cache import (
    CONTINUOUS_AGENT_SHIFT,
    cached_context_features,
    clean_heading_dense,
    extrapolate_agent_to_previous_token_step,
)


class TokenProcessor(torch.nn.Module):
    """Map polylines onto a fixed vocabulary, and prepare agents for rollout."""

    # The vocabulary is compared on this many points per polyline. Three is
    # enough to separate the shapes: start, middle and end already distinguish a
    # straight run from either turn, and more points only cost time.
    MAP_TOKEN_COMPARISON_POINTS = 3

    # Fields preprocessing already resolved per polyline, carried through
    # unchanged except that the encoder wants them as indices.
    MAP_TOKEN_INDEX_FIELDS = ("type", "pl_type", "light_type")

    def __init__(
        self,
        map_token_file: str,
    ) -> None:
        super().__init__()
        self.shift = CONTINUOUS_AGENT_SHIFT

        # The vocabulary ships beside this module, so the path is resolved
        # against the module rather than the working directory.
        self.map_token_file_path = os.path.join(
            os.path.dirname(__file__), map_token_file
        )
        self.init_map_token(self.map_token_file_path)

    @torch.no_grad()
    def forward(self, data: HeteroData) -> tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Return the tokenized map and the continuous agent features."""

        return self.tokenize_map(data), self.build_agent_features(data)

    def init_map_token(
        self,
        map_token_traj_path,
        sample_points=MAP_TOKEN_COMPARISON_POINTS,
    ) -> None:
        """Load the vocabulary and keep the two views of it this module needs.

        One view is flattened and handed to the encoder as the embedding table.
        The other keeps a few sample points per entry and is the one distances
        are measured against; it carries a leading axis so that it broadcasts
        against a batch of polylines.

        Neither is trained and neither belongs in a checkpoint, so both are
        registered as non-persistent buffers: they follow the module onto the
        GPU but never appear in a saved state.
        """

        with open(map_token_traj_path, "rb") as vocabulary_file:
            trajectories = pickle.load(vocabulary_file)["traj_src"]

        vocabulary = torch.tensor(trajectories, dtype=torch.float32)

        # [n_token, n_point * 2]
        self.register_buffer(
            "map_token_traj_src", vocabulary.flatten(1, 2), persistent=False
        )

        sample_steps = torch.linspace(
            0, vocabulary.shape[1] - 1, steps=sample_points
        ).long()
        # [1, n_token, sample_points, 2]
        self.register_buffer(
            "map_token_sample_pt",
            vocabulary[:, sample_steps].unsqueeze(0),
            persistent=False,
        )

    def _nearest_map_token(self, traj_pos: Tensor, traj_theta: Tensor) -> Tensor:
        """Index of the vocabulary entry each polyline is closest to.

        The polyline is first moved into its own frame, anchored at its first
        point and aligned with its own heading, because the vocabulary is stored
        in that frame too. Distance is the summed squared offset over the sample
        points; the square root would not change which entry wins.
        """

        anchor = traj_pos[:, 0]  # [n_pl, 2], the polyline's own origin
        local, _ = transform_to_local(
            pos_global=traj_pos,  # [n_pl, 3, 2]
            head_global=None,
            pos_now=anchor,
            head_now=traj_theta,  # [n_pl]
        )
        # [1, n_token, 3, 2] against [n_pl, 1, 3, 2] gives [n_pl, n_token]
        offsets = self.map_token_sample_pt - local.unsqueeze(1)
        return offsets.square().sum(dim=(-2, -1)).argmin(dim=-1)

    def tokenize_map(self, data: HeteroData) -> Dict[str, Tensor]:
        """Replace every map polyline with a vocabulary index and its pose."""

        polylines = data["map_save"]
        traj_pos = polylines["traj_pos"]  # [n_pl, 3, 2]
        traj_theta = polylines["traj_theta"]  # [n_pl]

        attributes = data["pt_token"]
        tokenized_map = {
            "token_idx": self._nearest_map_token(traj_pos, traj_theta),  # [n_pl]
            "token_traj_src": self.map_token_traj_src,  # [n_token, n_point * 2]
            "position": traj_pos[:, 0].contiguous(),  # [n_pl, 2]
            "orientation": traj_theta,  # [n_pl]
            "batch": attributes["batch"],  # [n_pl]
        }
        for field in self.MAP_TOKEN_INDEX_FIELDS:
            tokenized_map[field] = attributes[field].long()  # [n_pl]
        return tokenized_map

    def build_agent_features(
        self,
        data: HeteroData,
        return_preprocessed: bool = False,
    ) -> Dict[str, Tensor] | tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """
        Args:
            data: Batch containing the raw agent information.
            return_preprocessed: If True, also return the preprocessed time series
                alongside the agent features.

        Returns:
            Dict[str, Tensor] | tuple[Dict[str, Tensor], Dict[str, Tensor]]:
                - Default: continuous agent-feature dict used for training/evaluation.
                - Extra: preprocessed dict with ``valid [n_agent, n_step]``,
                  ``pos [n_agent, n_step, 2]``, ``heading [n_agent, n_step]``.
        """
        agent = data["agent"]
        valid = agent["valid_mask"]
        pos = agent["position"][..., :2].contiguous()
        vel = agent["velocity"]
        # Cached vehicle headings are sometimes half a turn out; fix them before
        # anything downstream treats them as a direction of travel.
        heading = clean_heading_dense(valid, agent["heading"])

        # A history window has to begin on a token boundary, so agents that
        # appear part-way through a block are carried back to the previous one.
        valid, pos, heading, vel = extrapolate_agent_to_previous_token_step(
            valid,
            pos,
            heading,
            vel,
            shift=self.shift,
        )

        agent_features = {
            "num_graphs": data.num_graphs,
            "id": agent["id"],
            "batch": agent["batch"],
            "type": agent["type"],
            "shape": agent["shape"],
            "ego_mask": agent["role"][:, 0],  # [n_agent]
        }

        if not self.training:
            (
                rollout_init_fine_pos_pair,
                rollout_init_fine_head_pair,
                rollout_init_fine_valid_pair,
            ) = self._build_rollout_init_fine_pair(
                valid=valid,
                pos=pos,
                heading=heading,
            )
            agent_features.update(
                {
                    "gt_pos_raw": self._at_token_steps(pos),
                    "gt_head_raw": self._at_token_steps(heading),
                    "gt_valid_raw": self._at_token_steps(valid),
                    "gt_z_raw": agent["position"][:, 10, 2],
                    "rollout_init_fine_pos_pair": rollout_init_fine_pos_pair,
                    "rollout_init_fine_head_pair": rollout_init_fine_head_pair,
                    "rollout_init_fine_valid_pair": rollout_init_fine_valid_pair,
                }
            )

        cached_context = cached_context_features(data["agent"])
        agent_features.update(
            {key: cached_context[key] for key in ("valid_mask", "gt_pos", "gt_heading")}
        )

        if return_preprocessed:
            return agent_features, {
                "valid": valid,
                "pos": pos,
                "heading": heading,
            }
        return agent_features

    def _at_token_steps(self, series: Tensor) -> Tensor:
        """Keep only the raw steps that land on a token boundary.

        The first boundary is skipped: it is the step the history ends on, not
        a step the model is asked to produce.
        """

        return series[:, self.shift :: self.shift]

    def _build_rollout_init_fine_pair(
        self,
        valid: Tensor,
        pos: Tensor,
        heading: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Build the last two real 10Hz states for the first closed-loop block.

        The current semi-continuous closed-loop uses raw step 10 as the current
        coarse timestep, so the most natural start state for the first
        dynamics-aware commit is the real delta between raw steps 9 and 10.

        Args:
            valid: Full validity mask, shape ``[n_agent, n_step]``.
            pos: Full center positions, shape ``[n_agent, n_step, 2]``.
            heading: Full headings, shape ``[n_agent, n_step]``.

        Returns:
            Tuple[Tensor, Tensor, Tensor]:
                - Last 2 fine center positions ``[n_agent, 2, 2]``
                - Last 2 fine headings ``[n_agent, 2]``
                - Last 2 fine validity flags ``[n_agent, 2]``
        """
        current_raw_step = min(self.shift * 2, pos.shape[1] - 1)
        start_step = max(current_raw_step - 1, 0)
        pos_pair = pos[:, start_step : current_raw_step + 1].contiguous()
        head_pair = heading[:, start_step : current_raw_step + 1].contiguous()
        valid_pair = valid[:, start_step : current_raw_step + 1].contiguous()
        if pos_pair.shape[1] == 2:
            return pos_pair, head_pair, valid_pair

        pos_pair = torch.cat([pos_pair, pos_pair], dim=1)
        head_pair = torch.cat([head_pair, head_pair], dim=1)
        valid_pair = torch.cat([valid_pair, valid_pair], dim=1)
        return pos_pair, head_pair, valid_pair
