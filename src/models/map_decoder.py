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
"""Give every map token a description of the road around it.

Preprocessing cuts the road network into short polylines and the token
processor replaces each one with an index into a fixed vocabulary of shapes.
That index says what a piece of road looks like but nothing about where it sits,
so on its own it cannot distinguish a lane in the middle of an intersection from
the same lane shape out on a straight.

This module supplies the missing context. Each token starts from its shape
embedding plus what preprocessing knows about it -- what kind of point it is,
what kind of polygon it belongs to, what its traffic light is doing -- and then
exchanges information with the tokens around it, several times over. Neighbours
are whatever lies within a fixed radius, and what passes along each edge is the
neighbour's pose relative to the receiver: how far, in what direction, and
turned by how much. Describing edges that way rather than by absolute position
is what lets the same junction be recognised anywhere on the map.

The map does not change while a scenario is simulated, so this runs once per
batch and its output is reused for every rollout step.
"""

import torch
import torch.nn as nn
from torch_cluster import radius_graph

from src.layers.attention import AttentionLayer
from src.layers.fourier import FourierEmbedding, MLPEmbedding
from src.common.geometry import angle_between_2d_vectors, wrap_angle
from src.common.weight_init import weight_init

# Label vocabularies, sized by what the preprocessing cache can emit.
_POINT_TYPE_COUNT = 12
_POLYGON_TYPE_COUNT = 6
_TRAFFIC_LIGHT_STATE_COUNT = 5

# An edge is described by distance, bearing and heading difference.
_EDGE_POSE_FEATURES = 3

# The vocabulary stores 11 points of two coordinates each, flattened.
_TOKEN_SHAPE_FEATURES = 22

# A cap on how many neighbours one token may take, so that a dense city block
# cannot make the edge list explode.
_MAX_NEIGHBOURS = 100


class SMARTMapDecoder(nn.Module):
    """Contextualize map tokens against the tokens around them."""

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dropout: float,
        num_freq_bands: int,
        pl2pl_radius: float,
    ) -> None:
        super().__init__()

        # Registration order below is also the order weight_init walks, so it
        # decides the random draw each parameter gets. Leave it alone.
        self.type_pt_emb = nn.Embedding(_POINT_TYPE_COUNT, hidden_dim)
        self.polygon_type_emb = nn.Embedding(_POLYGON_TYPE_COUNT, hidden_dim)
        self.light_pl_emb = nn.Embedding(_TRAFFIC_LIGHT_STATE_COUNT, hidden_dim)

        # Distance and angles are periodic and span several orders of
        # magnitude, so they are lifted onto a Fourier basis rather than fed in
        # raw.
        self.r_pt2pt_emb = FourierEmbedding(
            input_dim=_EDGE_POSE_FEATURES,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )

        attention_options = dict(
            hidden_dim=hidden_dim,
            head_dim=head_dim,
            num_heads=num_heads,
            dropout=dropout,
            # Both ends of every edge are map tokens, and the relative pose of
            # the neighbour is exactly what the layer should attend to.
            bipartite=False,
            has_pos_emb=True,
        )
        self.pt2pt_layers = nn.ModuleList(
            AttentionLayer(**attention_options) for _ in range(num_layers)
        )

        self.token_emb = MLPEmbedding(
            input_dim=_TOKEN_SHAPE_FEATURES, hidden_dim=hidden_dim
        )
        self.apply(weight_init)

        # Plain settings, read only by forward.
        self.num_layers = num_layers
        self.pl2pl_radius = pl2pl_radius

    def _embed_tokens(self, tokenized_map: dict) -> torch.Tensor:
        """Shape embedding for each token, plus everything preprocessing knows.

        The vocabulary is embedded once and then indexed, rather than embedded
        per token, because a batch holds far more tokens than the vocabulary has
        entries.
        """

        shape_table = self.token_emb(tokenized_map["token_traj_src"])
        features = shape_table[tokenized_map["token_idx"]]

        labelled = (
            (self.type_pt_emb, "type"),
            (self.polygon_type_emb, "pl_type"),
            (self.light_pl_emb, "light_type"),
        )
        labels = torch.stack(
            [embedding(tokenized_map[key]) for embedding, key in labelled]
        )
        return features + labels.sum(dim=0)

    def _neighbourhood(
        self, positions: torch.Tensor, batch: torch.Tensor
    ) -> torch.Tensor:
        """Edges between tokens close enough to be about the same piece of road.

        The batch index keeps the search inside one scenario, so tokens from two
        scenarios that happen to share coordinates are never joined.
        """

        return radius_graph(
            x=positions,
            r=self.pl2pl_radius,
            batch=batch,
            loop=False,
            max_num_neighbors=_MAX_NEIGHBOURS,
        )

    def _embed_edges(
        self,
        positions: torch.Tensor,
        headings: torch.Tensor,
        edges: torch.Tensor,
    ) -> torch.Tensor:
        """Describe every edge from the receiving token's point of view.

        Three numbers: how far away the neighbour is, which way it lies as seen
        by a receiver facing its own heading, and how much its heading differs.
        All three are invariant to where the pair sits on the map and to how the
        map is oriented, which is what makes a junction recognisable anywhere.
        """

        source, target = edges[0], edges[1]
        offset = positions[source] - positions[target]
        planar_offset = offset[:, :2]
        heading_delta = wrap_angle(headings[source] - headings[target])
        facing = torch.stack([headings.cos(), headings.sin()], dim=-1)

        pose = torch.stack(
            [
                torch.norm(planar_offset, p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=facing[target],
                    nbr_vector=planar_offset,
                ),
                heading_delta,
            ],
            dim=-1,
        )
        return self.r_pt2pt_emb(continuous_inputs=pose, categorical_embs=None)

    def forward(self, tokenized_map: dict) -> dict[str, torch.Tensor]:
        """Contextualize the tokens and pass their pose through unchanged."""

        positions = tokenized_map["position"]
        headings = tokenized_map["orientation"]

        features = self._embed_tokens(tokenized_map)
        edges = self._neighbourhood(positions, tokenized_map["batch"])
        edge_features = self._embed_edges(positions, headings, edges)

        for layer in self.pt2pt_layers:
            features = layer(features, edge_features, edges)

        # Pose and light state travel on because the agent side needs them to
        # place itself against the map.
        return {
            "pt_token": features,
            "position": positions,
            "orientation": headings,
            "light_type": tokenized_map["light_type"],
            "batch": tokenized_map["batch"],
        }
