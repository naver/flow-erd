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

"""Waymo Sim Agents submission packaging.

The model-facing metric state stays rank-local. At export time, rank-local
protobuf shards are optionally streamed to rank zero and packed into the
archive layout required by the Waymo challenge.
"""

from __future__ import annotations

import os
import shutil
import socket
import struct
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

import hydra
import torch.distributed as torch_dist
from omegaconf import ListConfig as AuthorList
from torch import Tensor as TorchTensor
from torchmetrics.metric import Metric as StreamingMetric
from waymo_open_dataset.protos import sim_agents_submission_pb2

from src.logging.ranked import RankedLogger
from src.waymo.submission import get_scenario_id_int_tensor, get_scenario_rollouts

log = RankedLogger(__name__, rank_zero_only=False)

_EXPORT_DIRECTORY = "sim_agents_2025_submission"
_STREAM_CHUNK_BYTES = 8 * 1024 * 1024
_UINT64 = struct.Struct("!Q")


def _distributed() -> bool:
    return torch_dist.is_available() and torch_dist.is_initialized()


def _global_rank() -> int:
    return int(torch_dist.get_rank()) if _distributed() else 0


def _hydra_output_root() -> Path:
    configured_runtime = hydra.core.hydra_config.HydraConfig.get().runtime
    return Path(configured_runtime.output_dir)


def _only_local_value(name: str, value: Any) -> Any:
    if not isinstance(value, list):
        return value
    if len(value) != 1:
        raise RuntimeError(
            f"Expected a single local submission state for {name}, got {len(value)}."
        )
    return value[0]


class SimAgentsSubmission(StreamingMetric):
    """Collect model rollouts and export Waymo-compatible submission shards."""

    _STATE_NAMES = (
        "scenario_id",
        "agent_id",
        "agent_batch",
        "pred_traj",
        "pred_z",
        "pred_head",
    )

    def __init__(
        self,
        is_active,
        method_name,
        authors: AuthorList,
        affiliation,
        description,
        method_link,
        account_name,
    ):
        super().__init__(sync_on_compute=False)
        self.is_active = is_active
        if not is_active:
            return

        normalized_authors = [
            str(author).strip() for author in authors if str(author).strip()
        ]
        normalized_affiliation = str(affiliation).strip()
        normalized_account = str(account_name).strip()
        required = {
            "authors": normalized_authors,
            "affiliation": normalized_affiliation,
            "account name": normalized_account,
        }
        missing = [label for label, value in required.items() if not value]
        if missing:
            label = missing[0]
            display = {
                "authors": "authors",
                "affiliation": "affiliation",
                "account name": "account name",
            }[label]
            raise ValueError(f"WOSAC submission {display} must be provided.")

        self.method_name = method_name
        self.authors = normalized_authors
        self.affiliation = normalized_affiliation
        self.description = description
        self.method_link = method_link
        self.account_name = normalized_account
        self.buffer_scenario_rollouts: list[
            sim_agents_submission_pb2.ScenarioRollouts
        ] = []
        self.i_file = 0
        self.submission_dir = _hydra_output_root() / _EXPORT_DIRECTORY
        self.submission_dir.mkdir(parents=True, exist_ok=True)
        self.submission_scenario_id: set[str] = set()
        self.data_keys = list(self._STATE_NAMES)
        for state_name in self._STATE_NAMES:
            self.add_state(state_name, default=[], dist_reduce_fx="cat")

    def update(
        self,
        scenario_id: list[str],
        agent_id: list[list[float]],
        agent_batch: TorchTensor,
        pred_traj: TorchTensor,
        pred_z: TorchTensor,
        pred_head: TorchTensor,
    ) -> None:
        incoming = (
            ("agent_id", agent_id),
            (
                "scenario_id",
                get_scenario_id_int_tensor(scenario_id, pred_traj.device),
            ),
            ("agent_batch", agent_batch),
            ("pred_traj", pred_traj),
            ("pred_z", pred_z),
            ("pred_head", pred_head),
        )
        for state_name, value in incoming:
            getattr(self, state_name).append(value)

    def compute(self) -> dict[str, TorchTensor]:
        return {name: getattr(self, name) for name in self.data_keys}

    def aggregate_current_batch(
        self,
    ) -> list[sim_agents_submission_pb2.ScenarioRollouts]:
        rollout_inputs = {
            name: _only_local_value(name, value)
            for name, value in self.compute().items()
        }
        rollouts = get_scenario_rollouts(**rollout_inputs)
        self.aggregate_rollouts(rollouts)
        self.reset()
        return rollouts

    def aggregate_rollouts(
        self,
        scenario_rollouts: list[sim_agents_submission_pb2.ScenarioRollouts],
    ) -> None:
        known_ids = self.submission_scenario_id
        pending = self.buffer_scenario_rollouts
        for rollout in scenario_rollouts:
            scenario_id = rollout.scenario_id
            if scenario_id in known_ids:
                continue
            known_ids.add(scenario_id)
            pending.append(rollout)
            if len(pending) >= 301:
                self._save_shard()
                pending = self.buffer_scenario_rollouts

    def save_sub_file(self) -> None:
        """Flush shards and create the challenge archive on global rank zero."""

        self._save_shard()
        if _distributed():
            torch_dist.barrier()

        archive_source = self._collect_multinode_shards_if_requested()
        if _global_rank() != 0:
            return

        shard_files = sorted(archive_source.glob("*.binproto"))
        if not shard_files:
            log.info(
                "No Sim Agents 2025 submission shards were produced. Skip tar.gz export."
            )
            return

        archive_name = f"{self.submission_dir.as_posix()}.tar.gz"
        log.info(f"Saving Sim Agents 2025 submission files to {archive_name}")
        compression = int(os.environ.get("FLOWERD_SUBMISSION_TAR_GZ_COMPRESSLEVEL", "1"))
        self._save_submission_archive(shard_files, archive_name, compression)
        log.info(f"DONE: Saved Sim Agents 2025 submission files to {archive_name}")
        self.i_file = 0

    def _save_submission_archive(
        self,
        shard_files: list[Path],
        tar_file_name: str,
        compresslevel: int,
    ) -> None:
        member_names = [
            self._build_archive_member_name(index, len(shard_files))
            for index in range(len(shard_files))
        ]
        pigz = shutil.which("pigz")
        if pigz is None:
            with tarfile.open(
                tar_file_name,
                mode="w:gz",
                compresslevel=compresslevel,
            ) as archive:
                for source, member_name in zip(shard_files, member_names, strict=True):
                    archive.add(source.as_posix(), arcname=member_name)
            return

        archive_path = Path(tar_file_name)
        link_root = archive_path.parent / f".{archive_path.name}.links.tmp"
        if link_root.exists():
            shutil.rmtree(link_root)
        link_root.mkdir(parents=True, exist_ok=True)
        try:
            for source, member_name in zip(shard_files, member_names, strict=True):
                os.link(source, link_root / member_name)
            with archive_path.open("wb") as destination:
                tar_process = subprocess.Popen(
                    ["tar", "-C", link_root.as_posix(), "-cf", "-", *member_names],
                    stdout=subprocess.PIPE,
                )
                if tar_process.stdout is None:
                    raise RuntimeError("tar did not expose its archive stream.")
                gzip_process = subprocess.Popen(
                    [pigz, f"-{compresslevel}"],
                    stdin=tar_process.stdout,
                    stdout=destination,
                )
                tar_process.stdout.close()
                gzip_status = gzip_process.wait()
                tar_status = tar_process.wait()
            if tar_status != 0 or gzip_status != 0:
                raise RuntimeError(
                    "Failed to create Sim Agents 2025 submission archive with "
                    f"pigz (tar_rc={tar_status}, pigz_rc={gzip_status})."
                )
        finally:
            shutil.rmtree(link_root, ignore_errors=True)

    def _collect_multinode_shards_if_requested(self) -> Path:
        stream_enabled = os.environ.get("FLOWERD_SUBMISSION_STREAM_SHARDS", "0") in {
            "1",
            "true",
            "TRUE",
        }
        if not _distributed() or not stream_enabled:
            return self.submission_dir

        rank = _global_rank()
        world_size = int(torch_dist.get_world_size())
        node_rank = int(os.environ.get("NODE_RANK", "0"))
        worker_nodes: list[int | None] = [None] * world_size
        torch_dist.all_gather_object(worker_nodes, node_rank)
        senders = [
            worker_rank
            for worker_rank, worker_node in enumerate(worker_nodes)
            if worker_node not in (None, 0)
        ]

        collection = (
            self.submission_dir.parent / f"{self.submission_dir.name}_rank0_collect"
        )
        if rank == 0:
            shutil.rmtree(collection, ignore_errors=True)
            collection.mkdir(parents=True, exist_ok=True)
            for source in sorted(self.submission_dir.glob("*.binproto")):
                shutil.copy2(source, collection / source.name)

        torch_dist.barrier()
        if rank == 0:
            self._receive_remote_shards(collection, len(senders))
        elif rank in senders:
            self._send_local_shards_to_rank0()
        torch_dist.barrier()

        if rank != 0:
            return self.submission_dir
        shard_count = sum(1 for _ in collection.glob("*.binproto"))
        log.info(
            "Collected Sim Agents 2025 submission shards from all nodes "
            f"into {collection} ({shard_count} files)."
        )
        return collection

    def _receive_remote_shards(
        self,
        collect_dir: Path,
        expected_connections: int,
    ) -> None:
        if expected_connections <= 0:
            return

        port = int(os.environ.get("FLOWERD_SUBMISSION_SHARD_STREAM_PORT", "29631"))
        configured_attempts = int(
            os.environ.get("FLOWERD_SUBMISSION_SHARD_STREAM_MAX_ATTEMPTS", "16")
        )
        attempt_limit = max(expected_connections * 3, configured_attempts)
        successes = 0
        attempts = 0
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("0.0.0.0", port))
            server.listen(expected_connections)
            while successes < expected_connections and attempts < attempt_limit:
                attempts += 1
                connection, _ = server.accept()
                with connection:
                    try:
                        self._receive_one_rank_shards(connection, collect_dir)
                    except Exception as exc:
                        log.warning(
                            "Failed while receiving Sim Agents 2025 submission shards "
                            f"on attempt {attempts}/{attempt_limit}; waiting for sender "
                            f"retry. Error: {exc}"
                        )
                    else:
                        successes += 1

        if successes != expected_connections:
            raise RuntimeError(
                "Failed to collect all remote Sim Agents 2025 submission shards: "
                f"{successes}/{expected_connections} connections succeeded after "
                f"{attempts} attempts."
            )

    def _send_local_shards_to_rank0(self) -> None:
        destination = os.environ.get("MASTER_ADDR", "127.0.0.1")
        port = int(os.environ.get("FLOWERD_SUBMISSION_SHARD_STREAM_PORT", "29631"))
        sources = sorted(self.submission_dir.glob("*.binproto"))
        deadline = time.time() + 120.0
        last_error: OSError | None = None
        while time.time() < deadline:
            try:
                with socket.create_connection(
                    (destination, port),
                    timeout=10.0,
                ) as connection:
                    self._send_one_rank_shards(connection, sources)
                return
            except OSError as exc:
                last_error = exc
                time.sleep(1.0)
        raise RuntimeError(
            "Failed to connect to rank-0 shard collection server at "
            f"{destination}:{port}."
        ) from last_error

    @classmethod
    def _receive_one_rank_shards(
        cls,
        conn: socket.socket,
        collect_dir: Path,
    ) -> None:
        for _ in range(cls._recv_uint64(conn)):
            encoded_name = cls._recv_exact(conn, cls._recv_uint64(conn))
            safe_name = Path(encoded_name.decode("utf-8")).name
            expected_size = cls._recv_uint64(conn)
            final_path = collect_dir / safe_name
            partial_path = final_path.with_suffix(final_path.suffix + ".part")
            try:
                with partial_path.open("wb") as destination:
                    remaining = expected_size
                    while remaining:
                        block = conn.recv(min(_STREAM_CHUNK_BYTES, remaining))
                        if not block:
                            raise RuntimeError(
                                f"Connection closed while receiving {safe_name}."
                            )
                        destination.write(block)
                        remaining -= len(block)
                actual_size = partial_path.stat().st_size
                if actual_size != expected_size:
                    raise RuntimeError(
                        f"Received size mismatch for {safe_name}: expected "
                        f"{expected_size}, got {actual_size}."
                    )
                partial_path.replace(final_path)
            except Exception:
                partial_path.unlink(missing_ok=True)
                raise

    @classmethod
    def _send_one_rank_shards(
        cls,
        conn: socket.socket,
        shard_files: list[Path],
    ) -> None:
        cls._send_uint64(conn, len(shard_files))
        for source in shard_files:
            name = source.name.encode("utf-8")
            cls._send_uint64(conn, len(name))
            conn.sendall(name)
            cls._send_uint64(conn, source.stat().st_size)
            with source.open("rb") as stream:
                while block := stream.read(_STREAM_CHUNK_BYTES):
                    conn.sendall(block)

    @staticmethod
    def _send_uint64(conn: socket.socket, value: int) -> None:
        conn.sendall(_UINT64.pack(int(value)))

    @classmethod
    def _recv_uint64(cls, conn: socket.socket) -> int:
        return _UINT64.unpack(cls._recv_exact(conn, _UINT64.size))[0]

    @staticmethod
    def _recv_exact(conn: socket.socket, n_bytes: int) -> bytes:
        received = bytearray()
        while len(received) < n_bytes:
            block = conn.recv(n_bytes - len(received))
            if not block:
                raise RuntimeError(
                    "Connection closed while receiving submission shard data."
                )
            received.extend(block)
        return bytes(received)

    def _save_shard(self) -> None:
        if not self.buffer_scenario_rollouts:
            return

        fields = {
            "submission_type": (
                sim_agents_submission_pb2.SimAgentsChallengeSubmission.SIM_AGENTS_SUBMISSION
            ),
            "account_name": self.account_name,
            "unique_method_name": self.method_name,
            "authors": self.authors,
            "affiliation": self.affiliation,
            "description": self.description,
            "method_link": self.method_link,
            "uses_lidar_data": False,
            "uses_camera_data": False,
            "uses_public_model_pretraining": False,
            "num_model_parameters": "7M",
            "acknowledge_complies_with_closed_loop_requirement": True,
        }
        submission = sim_agents_submission_pb2.SimAgentsChallengeSubmission(
            scenario_rollouts=self.buffer_scenario_rollouts,
            **fields,
        )
        shard_path = self.submission_dir / (
            f"submission-rank{_global_rank():02d}-{self.i_file:05d}.binproto"
        )
        log.info(f"Saving Sim Agents 2025 submission shard to {shard_path}")
        shard_path.write_bytes(submission.SerializeToString())
        self.i_file += 1
        self.buffer_scenario_rollouts = []

    @staticmethod
    def _build_archive_member_name(shard_index: int, num_shards: int) -> str:
        return f"submission.binproto-{shard_index:05d}-of-{num_shards:05d}"

    @staticmethod
    def _get_global_rank() -> int:
        return _global_rank()
