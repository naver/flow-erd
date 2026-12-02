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
#
# The algorithm implemented here also derives from SMART
# (https://github.com/rainmaker22/SMART/tree/0a312f3dca404b97d9e6a84a26839da9bed88956),
# Copyright SMART authors, Apache License 2.0 (licenses/SMART_LICENSE).
"""Describe every agent by the situation it is in.

The map decoder does this for road geometry; this module does it for the
vehicles, cyclists and pedestrians moving through it. Each agent starts from a
summary of how it has been moving, and is then placed in three relationships:
with its own past, with the agents around it, and with the road around it.
Those three are what let the model tell a car waiting at a red light from one
merging into traffic, even though both are momentarily stationary.

All three relationships are built the same way. Whatever is close enough is
connected, and what travels along each connection is the other end's pose as
seen by the receiver: how far, in what direction, and turned by how much. The
temporal connections carry one extra number, how many steps apart the two ends
are. Describing edges this way rather than by absolute position is what makes
the same situation recognisable anywhere on the map.
"""

from typing import Optional

import math
import torch
import torch.nn as nn
from torch_cluster import radius, radius_graph
from torch_geometric.utils import dense_to_sparse

from src.layers import MLPLayer
from src.layers.attention import AttentionLayer
from src.layers.fourier import FourierEmbedding, MLPEmbedding
from src.controls.traffic_lights import (
    NO_LANE_STATE_LIGHT_TYPE,
    resolve_light_time_delta_norm,
)
from src.common.geometry import angle_between_2d_vectors, safe_norm_2d, wrap_angle
from src.common.weight_init import weight_init


class SMARTAgentEncoder(nn.Module):
    """Place every agent in its temporal, social and road context."""

    # How many raw steps make up one token step.
    COMMIT_STEPS = 5

    # Label vocabularies, sized by what preprocessing can emit.
    AGENT_TYPE_COUNT = 3
    TRAFFIC_LIGHT_STATE_COUNT = 5

    # How many numbers describe one relationship. Edges between agents, and
    # between road and agent, carry distance, bearing and turn; temporal edges
    # add how many steps apart the two ends are. A fine history point carries
    # its own offset, heading and validity.
    AGENT_EDGE_FEATURES = 3
    ROAD_EDGE_FEATURES = 3
    TEMPORAL_EDGE_FEATURES = 4
    FINE_POINT_FEATURES = 5

    # Caps on how many neighbours one node may take, so a dense scene cannot
    # make the edge list explode.
    MAX_AGENT_NEIGHBOURS = 300
    MAX_ROAD_NEIGHBOURS = 300

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dropout: float,
        num_freq_bands: int,
        num_historical_steps: int,
        time_span: Optional[int],
        hist_drop_prob: float,
        num_future_steps: int,
        pl2a_radius: float,
        a2a_radius: float,
    ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.shift = self.COMMIT_STEPS

        # How far back an agent may look, and how much of that history is
        # dropped during training so the model cannot lean on it entirely.
        self.num_historical_steps = num_historical_steps
        self.time_span = time_span if time_span is not None else num_historical_steps
        self.hist_drop_prob = hist_drop_prob

        self.num_future_steps = num_future_steps
        self.pl2a_radius = pl2a_radius
        self.a2a_radius = a2a_radius

        def pose_embedding(input_dim: int) -> FourierEmbedding:
            """Lift a handful of distances and angles onto a Fourier basis.

            They are periodic and span several orders of magnitude, so feeding
            them in raw would waste most of the network's resolution.
            """

            return FourierEmbedding(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_freq_bands=num_freq_bands,
            )

        attention_options = dict(
            hidden_dim=hidden_dim,
            head_dim=head_dim,
            num_heads=num_heads,
            dropout=dropout,
            has_pos_emb=True,
        )

        def attention_stack(*, bipartite: bool) -> nn.ModuleList:
            """One round-trip of message passing per layer.

            ``bipartite`` says whether the two ends of an edge are different
            kinds of node; only the road-to-agent edges are.
            """

            return nn.ModuleList(
                AttentionLayer(bipartite=bipartite, **attention_options)
                for _ in range(num_layers)
            )

        # The order of the assignments below is also the order weight_init walks
        # them, so it decides the random draw each parameter gets. Leave it alone.
        self.type_a_emb = nn.Embedding(self.AGENT_TYPE_COUNT, hidden_dim)
        self.shape_emb = MLPLayer(3, hidden_dim, hidden_dim)
        self.light_pl2a_emb = nn.Embedding(self.TRAFFIC_LIGHT_STATE_COUNT, hidden_dim)

        self.fine_point_emb = pose_embedding(self.FINE_POINT_FEATURES)
        self.fine_pool_query = nn.Parameter(torch.empty(hidden_dim))
        self.fine_pool_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.fine_pool_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.fine_pool_out = MLPEmbedding(input_dim=hidden_dim, hidden_dim=hidden_dim)

        self.r_t_emb = pose_embedding(self.TEMPORAL_EDGE_FEATURES)
        self.r_pt2a_emb = pose_embedding(self.ROAD_EDGE_FEATURES)
        self.light_time_pl2a_emb = pose_embedding(1)
        self.r_a2a_emb = pose_embedding(self.AGENT_EDGE_FEATURES)

        self.t_attn_layers = attention_stack(bipartite=False)
        self.pt2a_attn_layers = attention_stack(bipartite=True)
        self.a2a_attn_layers = attention_stack(bipartite=False)

        self.apply(weight_init)
        # The pooling query is a single vector rather than a layer, so the
        # shared initializer has no rule for it.
        nn.init.normal_(self.fine_pool_query, mean=0.0, std=hidden_dim**-0.5)

    @staticmethod
    def _nodes_per_step(pos_a, head_a, head_vector_a, mask):
        """Lay out every (agent, step) pair as its own node.

        Agent-to-agent and road-to-agent edges both connect things that exist
        at one moment, so the step axis is folded into the node axis and the
        scene index says which scenario each node came from.
        """

        return (
            pos_a.transpose(0, 1).flatten(0, 1),
            head_a.transpose(0, 1).reshape(-1),
            head_vector_a.transpose(0, 1).reshape(-1, 2),
            mask.transpose(0, 1).reshape(-1),
        )

    @staticmethod
    def _relative_pose(
        rel_pos: torch.Tensor,
        ctr_vector: torch.Tensor,
        angle_delta: torch.Tensor,
        step_delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Describe one edge from the receiving end's point of view.

        Distance, the direction the other end lies in as seen by a receiver
        facing its own heading, and the difference in heading. None of the three
        changes if the whole scene is moved or rotated, which is what makes a
        situation recognisable wherever it happens. ``step_delta`` is the extra
        number the temporal edges carry.
        """

        planar = rel_pos[:, :2]
        parts = [
            safe_norm_2d(planar),
            angle_between_2d_vectors(ctr_vector=ctr_vector, nbr_vector=planar),
            angle_delta,
        ]
        if step_delta is not None:
            parts.append(step_delta)
        return torch.stack(parts, dim=-1)

    def agent_history_embedding(
        self,
        pos_a,
        head_vector_a,
        agent_type,
        agent_shape,
        valid_mask: Optional[torch.Tensor] = None,
        fine_pos_a: Optional[torch.Tensor] = None,
        fine_head_a: Optional[torch.Tensor] = None,
        fine_valid_mask: Optional[torch.Tensor] = None,
        fine_base_pos_a: Optional[torch.Tensor] = None,
        fine_base_head_a: Optional[torch.Tensor] = None,
    ):
        if valid_mask is None:
            raise ValueError(
                "valid_mask is required for agent motion features. Missing motion must "
                "not be treated as valid stationary motion."
            )
        n_agent, n_step, _ = pos_a.shape

        # What preprocessing knows about the agent itself, as opposed to how it
        # has been moving: what kind of road user it is, and how big it is.
        labelled = ((self.type_a_emb, agent_type.long()), (self.shape_emb, agent_shape))
        categorical_embs = [embedding(value) for embedding, value in labelled]
        feat_a = self._build_fine_history_embedding(
            fine_pos_a=fine_pos_a,
            fine_head_a=fine_head_a,
            fine_valid_mask=fine_valid_mask,
            fine_base_pos_a=fine_base_pos_a,
            fine_base_head_a=fine_base_head_a,
            valid_mask=valid_mask,
            categorical_embs=categorical_embs,
        )

        return feat_a

    def _build_fine_history_embedding(
        self,
        *,
        fine_pos_a: Optional[torch.Tensor],
        fine_head_a: Optional[torch.Tensor],
        fine_valid_mask: Optional[torch.Tensor],
        fine_base_pos_a: Optional[torch.Tensor],
        fine_base_head_a: Optional[torch.Tensor],
        valid_mask: torch.Tensor,
        categorical_embs: list[torch.Tensor],
    ) -> torch.Tensor:
        if (
            fine_pos_a is None
            or fine_head_a is None
            or fine_valid_mask is None
            or fine_base_pos_a is None
            or fine_base_head_a is None
        ):
            raise ValueError(
                "fine_pos/head/valid and fine_base_pos/head are required for "
                "continuous fine-history agent embedding."
            )
        n_agent, n_step, fine_steps, _ = fine_pos_a.shape
        expected_shapes = {
            "fine_head_a": (n_agent, n_step, fine_steps),
            "fine_valid_mask": (n_agent, n_step, fine_steps),
            "fine_base_pos_a": (n_agent, n_step, 2),
            "fine_base_head_a": (n_agent, n_step),
            "valid_mask": (n_agent, n_step),
        }
        actual_shapes = {
            "fine_head_a": tuple(fine_head_a.shape),
            "fine_valid_mask": tuple(fine_valid_mask.shape),
            "fine_base_pos_a": tuple(fine_base_pos_a.shape),
            "fine_base_head_a": tuple(fine_base_head_a.shape),
            "valid_mask": tuple(valid_mask.shape),
        }
        for key, expected in expected_shapes.items():
            if actual_shapes[key] != expected:
                raise ValueError(
                    f"{key} shape must be {expected}, got {actual_shapes[key]}."
                )

        rel_pos = fine_pos_a - fine_base_pos_a.unsqueeze(2)
        cos_base = fine_base_head_a.cos().unsqueeze(-1)
        sin_base = fine_base_head_a.sin().unsqueeze(-1)
        dx = rel_pos[..., 0]
        dy = rel_pos[..., 1]
        local_x = dx * cos_base + dy * sin_base
        local_y = -dx * sin_base + dy * cos_base
        rel_head = wrap_angle(fine_head_a - fine_base_head_a.unsqueeze(-1))
        tau = torch.arange(
            1,
            fine_steps + 1,
            device=fine_pos_a.device,
            dtype=fine_pos_a.dtype,
        ) / float(fine_steps)
        tau = tau.view(1, 1, fine_steps).expand(n_agent, n_step, fine_steps)
        point_feature = torch.stack(
            [local_x, local_y, rel_head.cos(), rel_head.sin(), tau],
            dim=-1,
        )
        point_feature = point_feature.masked_fill(~fine_valid_mask.unsqueeze(-1), 0.0)

        flat_count = n_agent * n_step * fine_steps
        categorical_point_embs = [
            emb.repeat_interleave(repeats=n_step * fine_steps, dim=0)
            for emb in categorical_embs
        ]
        point_emb = self.fine_point_emb(
            continuous_inputs=point_feature.reshape(
                flat_count, point_feature.shape[-1]
            ),
            categorical_embs=categorical_point_embs,
        ).view(n_agent, n_step, fine_steps, self.hidden_dim)

        key = self.fine_pool_key(point_emb)
        value = self.fine_pool_value(point_emb)
        logits = (key * self.fine_pool_query.view(1, 1, 1, -1)).sum(dim=-1)
        logits = logits / math.sqrt(float(self.hidden_dim))
        logits = logits.masked_fill(~fine_valid_mask, torch.finfo(logits.dtype).min)
        point_weights = torch.softmax(logits, dim=-1).masked_fill(~fine_valid_mask, 0.0)
        pooled = (point_weights.unsqueeze(-1) * value).sum(dim=2)
        segment_valid = fine_valid_mask.all(dim=-1) & valid_mask.bool()
        pooled = pooled.masked_fill(~segment_valid.unsqueeze(-1), 0.0)
        pooled = self.fine_pool_out(pooled)
        return pooled.masked_fill(~segment_valid.unsqueeze(-1), 0.0)

    @staticmethod
    def _build_motion_valid_mask(
        pos_a: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n_agent, n_step, _ = pos_a.shape
        motion_valid_a = torch.zeros(
            n_agent,
            n_step,
            device=pos_a.device,
            dtype=torch.bool,
        )
        if n_step <= 1:
            return motion_valid_a

        if valid_mask is None:
            raise ValueError(
                "valid_mask is required to build motion_valid. Missing motion must "
                "not be treated as valid stationary motion."
            )

        if tuple(valid_mask.shape) != (n_agent, n_step):
            raise ValueError(
                "valid_mask shape must match the first two dimensions of pos_a, "
                f"got {tuple(valid_mask.shape)} and {(n_agent, n_step)}."
            )
        motion_valid_a[:, 1:] = valid_mask[:, 1:].bool() & valid_mask[:, :-1].bool()
        return motion_valid_a

    @staticmethod
    def _build_motion_vector(
        pos_a: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n_agent, n_step, traj_dim = pos_a.shape
        motion_vector_a = pos_a.new_zeros(n_agent, n_step, traj_dim)
        if n_step <= 1:
            return motion_vector_a

        step_delta = pos_a[:, 1:] - pos_a[:, :-1]
        motion_valid_a = SMARTAgentEncoder._build_motion_valid_mask(pos_a, valid_mask)
        # Invalid samples are stored at the origin; keep the value at zero and
        # expose missingness through the separate motion_valid feature.
        step_delta = step_delta.masked_fill(~motion_valid_a[:, 1:].unsqueeze(-1), 0.0)
        motion_vector_a[:, 1:] = step_delta
        return motion_vector_a

    @staticmethod
    def _build_motion_feature_from_vector(
        motion_vector_a: torch.Tensor,
        head_vector_a: torch.Tensor,
        motion_valid_a: torch.Tensor,
    ) -> torch.Tensor:
        return torch.stack(
            [
                safe_norm_2d(motion_vector_a[..., :2]),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_a,
                    nbr_vector=motion_vector_a[..., :2],
                ),
                motion_valid_a.to(dtype=motion_vector_a.dtype),
            ],
            dim=-1,
        )

    @staticmethod
    def _build_motion_feature(
        pos_a: torch.Tensor,
        head_vector_a: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        motion_vector_a = SMARTAgentEncoder._build_motion_vector(pos_a, valid_mask)
        motion_valid_a = SMARTAgentEncoder._build_motion_valid_mask(pos_a, valid_mask)
        return SMARTAgentEncoder._build_motion_feature_from_vector(
            motion_vector_a=motion_vector_a,
            head_vector_a=head_vector_a,
            motion_valid_a=motion_valid_a,
        )

    def build_temporal_edge(
        self,
        mask,
        pos_a,
        head_a,
        head_vector_a,
        inference_mask=None,
    ):
        # Here the agent axis is folded away instead: a temporal edge only ever
        # joins one agent to its own earlier self.
        pos_t, head_t, head_vector_t = (
            tensor.flatten(0, 1) for tensor in (pos_a, head_a, head_vector_a)
        )

        if self.hist_drop_prob > 0 and self.training:
            # Hide part of the history during training so the model cannot
            # depend on a complete track being available.
            keep_probability = 1.0 - self.hist_drop_prob
            keep = torch.bernoulli(
                torch.full_like(mask, keep_probability, dtype=torch.float)
            )
            mask = mask & keep.bool()

        other_end = mask if inference_mask is None else inference_mask
        pairs = mask.unsqueeze(2) & other_end.unsqueeze(1)

        edge_index_t = dense_to_sparse(pairs)[0]
        earlier, later = edge_index_t[0], edge_index_t[1]
        # Keep each pair once, pointing backwards in time, and no further back
        # than the span the model is allowed to look.
        within_reach = (later > earlier) & (
            later - earlier <= self.time_span / self.shift
        )
        edge_index_t = edge_index_t[:, within_reach]
        source, target = edge_index_t[0], edge_index_t[1]
        r_t = self._relative_pose(
            rel_pos=pos_t[source] - pos_t[target],
            ctr_vector=head_vector_t[target],
            angle_delta=wrap_angle(head_t[source] - head_t[target]),
            step_delta=source - target,
        )
        return edge_index_t, self.r_t_emb(continuous_inputs=r_t, categorical_embs=None)

    def build_interaction_edge(
        self,
        pos_a,
        head_a,
        head_vector_a,
        batch_s,
        mask,
    ):
        pos_s, head_s, head_vector_s, mask = self._nodes_per_step(
            pos_a, head_a, head_vector_a, mask
        )
        valid_node_idx = torch.nonzero(mask, as_tuple=False).flatten()
        if valid_node_idx.numel() == 0:
            edge_index_a2a = torch.empty(2, 0, device=pos_a.device, dtype=torch.long)
            r_a2a = self.r_a2a_emb(
                continuous_inputs=pos_a.new_zeros((0, self.r_a2a_emb.input_dim)),
                categorical_embs=None,
            )
            return edge_index_a2a, r_a2a

        pos_valid = pos_s[valid_node_idx]
        batch_valid = batch_s[valid_node_idx]
        edge_index_a2a = radius_graph(
            x=pos_valid[:, :2],
            r=self.a2a_radius,
            batch=batch_valid,
            loop=False,
            max_num_neighbors=300,
        )
        edge_index_a2a = valid_node_idx[edge_index_a2a]
        source, target = edge_index_a2a[0], edge_index_a2a[1]
        r_a2a = self._relative_pose(
            rel_pos=pos_s[source] - pos_s[target],
            ctr_vector=head_vector_s[target],
            angle_delta=wrap_angle(head_s[source] - head_s[target]),
        )
        return edge_index_a2a, self.r_a2a_emb(
            continuous_inputs=r_a2a, categorical_embs=None
        )

    def build_map2agent_edge(
        self,
        pos_a,
        head_a,
        head_vector_a,
        mask,
        batch_s,
        pos_pl,
        orient_pl,
        batch_pl,
        light_type: Optional[torch.Tensor] = None,
        light_time_delta_norm: Optional[torch.Tensor] = None,
    ):
        n_agent, n_step = pos_a.shape[:2]
        pos_s, head_s, head_vector_s, mask_pl2a = self._nodes_per_step(
            pos_a, head_a, head_vector_a, mask
        )
        has_light_type = light_type is not None
        if has_light_type:
            light_type = light_type.to(device=pos_pl.device, dtype=torch.long)
        # ``torch_cluster.radius``, like ``radius_graph``, silently assumes the
        # batch index is monotonically non-decreasing for group separation.
        # The caller builds ``batch_s`` as ``agent_features["batch"].repeat(n_step)``,
        # so the scene index drops from a large value back to a small one between steps.
        # Calling it as-is silently drops some map-agent edges within a scene,
        # leaving some agents trained without map information from their own scene.
        # We sort both batches right before calling ``radius`` and map the returned
        # edge index back to the original order so downstream feature computation
        # keeps working unchanged.
        sort_order_x = torch.argsort(batch_s, stable=True)
        sort_order_y = torch.argsort(batch_pl, stable=True)
        edge_index_pl2a_sorted = radius(
            x=pos_s[sort_order_x, :2],
            y=pos_pl[sort_order_y, :2],
            r=self.pl2a_radius,
            batch_x=batch_s[sort_order_x],
            batch_y=batch_pl[sort_order_y],
            max_num_neighbors=300,
        )
        edge_index_pl2a = torch.stack(
            [
                sort_order_y[edge_index_pl2a_sorted[0]],
                sort_order_x[edge_index_pl2a_sorted[1]],
            ],
            dim=0,
        )
        edge_index_pl2a = edge_index_pl2a[:, mask_pl2a[edge_index_pl2a[1]]]
        road_end, agent_end = edge_index_pl2a[0], edge_index_pl2a[1]
        r_pl2a = self._relative_pose(
            rel_pos=pos_pl[road_end] - pos_s[agent_end],
            ctr_vector=head_vector_s[agent_end],
            angle_delta=wrap_angle(orient_pl[road_end] - head_s[agent_end]),
        )
        r_pl2a = self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
        if has_light_type and edge_index_pl2a.numel() > 0:
            edge_light_type = light_type[edge_index_pl2a[0]]
            signal_edge_mask = edge_light_type != NO_LANE_STATE_LIGHT_TYPE
            if signal_edge_mask.any():
                light_time_delta_norm = resolve_light_time_delta_norm(
                    light_time_delta_norm=light_time_delta_norm,
                    num_agents=n_agent,
                    num_steps=n_step,
                    device=pos_pl.device,
                    dtype=pos_pl.dtype,
                    shift_steps=self.shift,
                )
                light_time_delta_flat = light_time_delta_norm.transpose(0, 1).reshape(
                    -1
                )
                signal_edge_index = signal_edge_mask.nonzero(as_tuple=False).flatten()
                signal_light_type = edge_light_type[signal_edge_index]
                signal_light_time = light_time_delta_flat[
                    edge_index_pl2a[1, signal_edge_index]
                ].unsqueeze(-1)
                light_bias = self.light_time_pl2a_emb(
                    continuous_inputs=signal_light_time,
                    categorical_embs=[self.light_pl2a_emb(signal_light_type)],
                )
                r_pl2a = r_pl2a.index_add(0, signal_edge_index, light_bias)
        return edge_index_pl2a, r_pl2a
