# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch_geometric.loader import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@hydra.main(version_base=None, config_path="../../configs", config_name="run")
def main(cfg: DictConfig) -> None:
    cache_root = os.environ.get("FLOWERD_CACHE_ROOT")
    checkpoint = os.environ.get("FLOWERD_BENCHMARK_CHECKPOINT")
    if not cache_root or not checkpoint:
        raise SystemExit(
            "Set FLOWERD_CACHE_ROOT and FLOWERD_BENCHMARK_CHECKPOINT before running."
        )
    cfg.paths.cache_root = cache_root
    ckpt_path = Path(checkpoint).expanduser().resolve()

    from src.models.smart_flow import SMARTFlow
    from src.waymo.submission import (
        get_scenario_id_int_tensor,
        get_scenario_rollouts,
    )

    model = SMARTFlow.load_from_checkpoint(
        ckpt_path.as_posix(),
        model_config=cfg.model.model_config,
        map_location="cuda",
    )
    model = model.eval().cuda()

    datamodule = instantiate(cfg.data, cache_root=str(cfg.paths.cache_root))
    datamodule.setup("validate")
    loader = DataLoader(
        datamodule.val_dataset,
        batch_size=24,
        shuffle=False,
        num_workers=0,
    )
    batch = next(iter(loader)).cuda()

    with torch.inference_mode():
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        tokenized_map, agent_features = model.token_processor(batch)
        torch.cuda.synchronize()
        timings["tokenize"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        map_feature = model.encoder.encode_map(tokenized_map)
        torch.cuda.synchronize()
        timings["encode_map"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        denoise_pred = model.encoder.forward_from_map_feature(
            map_feature=map_feature,
            agent_features=agent_features,
            anchor_mask_key="flow_eval_mask",
        )
        torch.cuda.synchronize()
        timings["open_context"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = model.encoder.sample_open_loop_future(
            anchor_hidden=denoise_pred["anchor_hidden"],
            anchor_mask=denoise_pred["anchor_mask"],
            sampling_scheme=model.rollout_sampling,
            sampling_seed=model._get_validation_batch_seed(0),
        )
        torch.cuda.synchronize()
        timings["open_sample"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred_traj, pred_z, pred_head = model._run_closed_loop_rollouts(
            batch,
            agent_features,
            map_feature,
        )
        torch.cuda.synchronize()
        timings["closed_rollouts"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        scenario_rollouts = get_scenario_rollouts(
            scenario_id=get_scenario_id_int_tensor(
                batch["scenario_id"], pred_traj.device
            ),
            agent_id=batch["agent"]["id"],
            agent_batch=batch["agent"]["batch"],
            pred_traj=pred_traj,
            pred_z=pred_z,
            pred_head=pred_head,
        )
        timings["scenario_rollouts"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        model.sim_agents_metrics.update_from_scenario_rollouts(
            batch["tfrecord_path"], scenario_rollouts
        )
        timings["metric_update"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        metrics = model.sim_agents_metrics.compute()
        timings["metric_compute"] = time.perf_counter() - t0

    output = {
        "timings_seconds": {key: round(value, 4) for key, value in timings.items()},
        "metric_preview": {
            key: float(value) for key, value in list(metrics.items())[:5]
        },
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
