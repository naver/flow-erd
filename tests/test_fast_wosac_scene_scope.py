# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from types import SimpleNamespace

import torch

import src.models.smart_flow as smart_flow_module
from src.models.smart_flow import SMARTFlow


def _model_for_scope(*, scorer_scene_num: int, trainer):
    model = object.__new__(SMARTFlow)
    model.scorer_scene_num = scorer_scene_num
    model._scorer_batch_count = 0
    model._fabric = None
    model._jit_is_scripting = False
    model._trainer = trainer
    model._scorer_scene_num_last_key = None
    model._scorer_val_limit_last_key = None
    return model


def test_scorer_scene_num_expands_int_val_limit_to_requested_scene_scope() -> None:
    trainer = SimpleNamespace(
        world_size=1,
        global_rank=0,
        limit_val_batches=60,
        datamodule=SimpleNamespace(val_batch_size=4),
        is_global_zero=False,
    )
    model = _model_for_scope(scorer_scene_num=1680, trainer=trainer)

    model._configure_fast_wosac_validation_scope()

    assert model._scorer_batch_count == 420
    assert trainer.limit_val_batches == 420


def test_scorer_scene_num_expands_fractional_val_limit_when_too_small() -> None:
    trainer = SimpleNamespace(
        world_size=6,
        global_rank=0,
        limit_val_batches=0.01,
        datamodule=SimpleNamespace(val_batch_size=12, val_dataset=range(44097)),
        is_global_zero=False,
    )
    model = _model_for_scope(scorer_scene_num=1680, trainer=trainer)

    model._configure_fast_wosac_validation_scope()

    assert model._scorer_batch_count == 24
    assert trainer.limit_val_batches == 24


def test_scorer_scene_num_keeps_existing_val_limit_when_large_enough() -> None:
    trainer = SimpleNamespace(
        world_size=6,
        global_rank=0,
        limit_val_batches=0.1,
        datamodule=SimpleNamespace(val_batch_size=12, val_dataset=range(44097)),
        is_global_zero=False,
    )
    model = _model_for_scope(scorer_scene_num=1680, trainer=trainer)

    model._configure_fast_wosac_validation_scope()

    assert model._scorer_batch_count == 24
    assert trainer.limit_val_batches == 0.1


def test_zero_scorer_scene_num_disables_scoring() -> None:
    trainer = SimpleNamespace(
        world_size=8,
        global_rank=0,
        limit_val_batches=1.0,
        datamodule=SimpleNamespace(val_batch_size=4),
        is_global_zero=False,
    )
    model = _model_for_scope(scorer_scene_num=0, trainer=trainer)
    model._scorer_batch_count = 100

    model._configure_fast_wosac_validation_scope()

    assert model._scorer_batch_count == 0
    assert trainer.limit_val_batches == 1.0


def test_positive_scorer_scene_num_always_enforces_exact_count() -> None:
    model = object.__new__(SMARTFlow)
    model.val_open_loop = False
    model.scorer_scene_num = 1792
    model.closed_loop_metric_name = "closed"
    model.sim_agents_submission = SimpleNamespace(is_active=False)
    model.sim_agents_metrics = SimpleNamespace(
        compute=lambda: {
            "closed": torch.tensor(0.0),
            "val_closed/sim_agents_2025/scenario_counter": torch.tensor(1791.0),
        },
    )
    model._should_compute_closed_loop_minade = lambda: False
    model.wosac_distribution_metrics = None

    original_log_reset = smart_flow_module.log_and_reset_wosac_distribution_metric
    smart_flow_module.log_and_reset_wosac_distribution_metric = lambda **kwargs: None
    try:
        try:
            model.on_validation_epoch_end()
        except RuntimeError as error:
            assert "requires exactly" in str(error)
        else:
            raise AssertionError("scene-count mismatch did not fail")
    finally:
        smart_flow_module.log_and_reset_wosac_distribution_metric = original_log_reset
