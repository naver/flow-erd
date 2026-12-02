# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Dataset-free checks against an independent pooled V-CPD oracle."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from runpy import run_path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchmetrics")

# Import only the tensor metric, not src.metrics' TensorFlow/Waymo entry points.
METRICS = run_path(
    Path(__file__).resolve().parents[2] / "src/metrics/wosac_distribution_metrics.py"
)
WOSACDistributionMetrics = METRICS["WOSACDistributionMetrics"]
OLD_CPD = "val_closed/WOSAC-CPD/value"
OLD_CES = "val_closed/WOSAC-CES/value"
VCPD = "val_closed/WOSAC-V-CPD"


def _case(seed: int, *, rollouts: int = 4) -> dict:
    rng = np.random.default_rng(seed)
    agents, steps = 9, 5
    return {
        "pred_traj": torch.tensor(
            rng.normal(size=(agents, rollouts, steps, 2)), dtype=torch.float32
        ),
        "agent_type": torch.tensor([0, 1, 2, 0, 2, 0, 1, 0, 2]),
        "agent_batch": torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2]),
        "gt_traj": torch.tensor(
            rng.normal(size=(agents, steps, 2)), dtype=torch.float32
        ),
        "gt_valid_mask": torch.tensor(rng.random((agents, steps)) > 0.2),
        "current_pos": torch.zeros(agents, 2),
        "agent_valid_mask": torch.tensor([True] * 8 + [False]),
        "agent_rollout_valid_mask": torch.tensor(rng.random((agents, rollouts)) > 0.3),
        "agent_validity_known": torch.ones(agents, dtype=torch.bool),
    }


def _oracle(case: dict, scales: list[float]) -> tuple[float, float, float]:
    """Loop over original slots and pairs, without production helpers."""
    pred = case["pred_traj"].detach().numpy().astype(np.float64)
    types = case["agent_type"].numpy()
    scenes = case["agent_batch"].numpy()
    active = case["agent_valid_mask"].numpy()
    valid_steps = case["gt_valid_mask"].numpy()
    valid = case["agent_rollout_valid_mask"].numpy()
    known = case["agent_validity_known"].numpy()
    cpd_scenes, vcpd_scenes, reference_scenes = [], [], []
    for scene in np.unique(scenes):
        rows = np.flatnonzero((scenes == scene) & active)
        if rows.size == 0:
            continue
        slots = valid_steps[rows].copy()
        # Preserve the pre-existing CPD fallback for an entirely absent GT mask.
        if not slots.any():
            slots[:] = True
        denominator = int(slots.sum())
        raw_pairs, gated_pairs = [], []
        for left in range(pred.shape[1] - 1):
            for right in range(left + 1, pred.shape[1]):
                raw_energy, gated_energy = 0.0, 0.0
                for local_row, row in enumerate(rows):
                    keep = types[row] != 0 or (valid[row, left] and valid[row, right])
                    for step in range(pred.shape[2]):
                        if not slots[local_row, step]:
                            continue
                        for axis in range(2):
                            # The production code intentionally computes deltas
                            # and their squares in float32 before accumulation.
                            delta = np.float32(
                                np.float32(pred[row, left, step, axis])
                                - np.float32(pred[row, right, step, axis])
                            )
                            energy = float(np.float32(delta * delta))
                            energy /= scales[int(types[row])] ** 2
                            raw_energy += energy
                            if keep:
                                gated_energy += energy
                raw_pairs.append(math.sqrt(raw_energy / denominator))
                gated_pairs.append(math.sqrt(gated_energy / denominator))
        if not raw_pairs:
            continue
        cpd_scenes.append(float(np.mean(raw_pairs)))
        if known[rows].all():
            reference_scenes.append(float(np.mean(raw_pairs)))
            vcpd_scenes.append(float(np.mean(gated_pairs)))
    return (
        float(np.mean(cpd_scenes)),
        float(np.mean(vcpd_scenes)),
        float(np.mean(reference_scenes)),
    )


def _metric(case: dict, scales: list[float] | None = None):
    metric = WOSACDistributionMetrics(
        prefix="val_closed", type_scale=scales or [1.0, 1.0, 1.0]
    )
    metric.update(**case)
    return metric


@pytest.mark.parametrize("seed", range(20))
def test_vcpd_matches_independent_randomized_loop_oracle(seed: int) -> None:
    case = _case(seed)
    scales = [2.5, 0.75, 1.25]
    expected_cpd, expected_vcpd, expected_reference = _oracle(case, scales)
    result = _metric(case, scales).compute()
    assert float(result[OLD_CPD]) == pytest.approx(expected_cpd, rel=2e-7)
    assert float(result[f"{VCPD}/value"]) == pytest.approx(expected_vcpd, rel=2e-7)
    assert float(result[f"{VCPD}/CPD_reference"]) == pytest.approx(
        expected_reference, rel=2e-7
    )
    assert float(result[f"{VCPD}/scenario_count"]) == 3.0
    assert float(result[f"{VCPD}/scenario_coverage"]) == 1.0
    assert result[f"{VCPD}/value"] <= result[f"{VCPD}/CPD_reference"]


def test_invalid_vehicle_zeroes_only_its_contribution_and_keeps_denominator() -> None:
    case = {
        "pred_traj": torch.tensor([[[[0.0, 0.0]], [[2.0, 0.0]]]] * 2),
        "agent_type": torch.tensor([0, 0]),
        "agent_batch": torch.tensor([0, 0]),
        "agent_rollout_valid_mask": torch.tensor([[True, True], [False, True]]),
        "agent_validity_known": torch.tensor([True, True]),
    }
    result = _metric(case).compute()
    assert float(result[OLD_CPD]) == 2.0
    # One of two equally weighted agents remains: sqrt(4 / ORIGINAL 2).
    assert float(result[f"{VCPD}/value"]) == pytest.approx(math.sqrt(2.0))
    assert float(result[f"{VCPD}/value"]) > 0.0
    assert float(result[f"{VCPD}/value"]) < 2.0


def test_invalid_vehicle_pairs_keep_all_pair_slots() -> None:
    case = {
        "pred_traj": torch.tensor([[[[0.0, 0.0]], [[2.0, 0.0]], [[4.0, 0.0]]]]),
        "agent_type": torch.tensor([0]),
        "agent_batch": torch.tensor([0]),
        "agent_rollout_valid_mask": torch.tensor([[True, True, False]]),
        "agent_validity_known": torch.tensor([True]),
    }
    result = _metric(case).compute()
    assert float(result[OLD_CPD]) == pytest.approx(8.0 / 3.0)
    assert float(result[f"{VCPD}/value"]) == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize("agent_type", [1, 2])
def test_pedestrians_and_cyclists_keep_their_full_contribution(agent_type: int) -> None:
    case = {
        "pred_traj": torch.tensor([[[[0.0, 0.0]], [[6.0, 0.0]]]]),
        "agent_type": torch.tensor([agent_type]),
        "agent_batch": torch.tensor([0]),
        "agent_rollout_valid_mask": torch.tensor([[False, False]]),
        "agent_validity_known": torch.tensor([True]),
    }
    result = _metric(case).compute()
    assert torch.equal(result[OLD_CPD], result[f"{VCPD}/value"])
    assert float(result[f"{VCPD}/value"]) == 6.0


@pytest.mark.parametrize("scales", [[1.0, 1.0, 1.0], [2.5, 0.75, 1.25]])
def test_all_valid_vcpd_equals_cpd_exactly(scales: list[float]) -> None:
    case = _case(81)
    case["agent_rollout_valid_mask"].fill_(True)
    result = _metric(case, scales).compute()
    assert torch.equal(result[OLD_CPD], result[f"{VCPD}/value"])
    assert torch.equal(result[OLD_CPD], result[f"{VCPD}/CPD_reference"])


def test_all_violating_vehicles_report_zero_not_nan() -> None:
    case = _case(82)
    case["agent_type"].zero_()
    case["agent_rollout_valid_mask"].zero_()
    result = _metric(case).compute()
    assert float(result[f"{VCPD}/value"]) == 0.0
    assert float(result[f"{VCPD}/scenario_count"]) == 3.0


def test_unknown_vehicle_excludes_whole_scenario_but_preserves_plain_cpd() -> None:
    case = _case(83)
    case["agent_validity_known"][3] = False
    expected_cpd, expected_vcpd, expected_reference = _oracle(case, [1.0] * 3)
    result = _metric(case).compute()
    assert float(result[OLD_CPD]) == pytest.approx(expected_cpd, rel=2e-7)
    assert float(result[f"{VCPD}/value"]) == pytest.approx(expected_vcpd, rel=2e-7)
    assert float(result[f"{VCPD}/CPD_reference"]) == pytest.approx(
        expected_reference, rel=2e-7
    )
    assert float(result[f"{VCPD}/scenario_count"]) == 2.0
    assert float(result[f"{VCPD}/scenario_coverage"]) == pytest.approx(2.0 / 3.0)


def test_unknown_current_invalid_agent_does_not_exclude_scenario() -> None:
    case = _case(84)
    case["agent_validity_known"][-1] = False
    result = _metric(case).compute()
    assert float(result[f"{VCPD}/scenario_count"]) == 3.0


def test_no_known_scenario_omits_vcpd_logs() -> None:
    case = _case(85)
    case["agent_validity_known"].zero_()
    result = _metric(case).compute()
    assert OLD_CPD in result and OLD_CES in result
    assert not any(key.startswith(VCPD) for key in result)


def test_updates_without_validity_keep_same_cohort_reference_and_coverage() -> None:
    known_case, unknown_case = _case(92), _case(93)
    metric = _metric(known_case)
    metric.update(
        **{
            key: value
            for key, value in unknown_case.items()
            if key not in {"agent_rollout_valid_mask", "agent_validity_known"}
        }
    )
    result = metric.compute()
    known_result = _metric(known_case).compute()
    assert torch.equal(result[f"{VCPD}/value"], known_result[f"{VCPD}/value"])
    assert torch.equal(
        result[f"{VCPD}/CPD_reference"], known_result[f"{VCPD}/CPD_reference"]
    )
    assert float(result[f"{VCPD}/scenario_count"]) == 3.0
    assert float(result[f"{VCPD}/scenario_coverage"]) == 0.5
    known_cpd = _oracle(known_case, [1.0] * 3)[0]
    unknown_cpd = _oracle(unknown_case, [1.0] * 3)[0]
    assert float(result[OLD_CPD]) == pytest.approx(
        (known_cpd + unknown_cpd) / 2, rel=2e-7
    )


@pytest.mark.parametrize("fixed_scale", [True, False])
def test_old_cpd_ces_are_bit_exact_with_or_without_new_inputs(
    fixed_scale: bool,
) -> None:
    case = _case(86)
    kwargs = {"type_scale": [2.5, 0.75, 1.25]} if fixed_scale else {}
    before = WOSACDistributionMetrics(prefix="val_closed", **kwargs)
    after = WOSACDistributionMetrics(prefix="val_closed", **kwargs)
    old_case = {
        key: value
        for key, value in case.items()
        if key not in {"agent_rollout_valid_mask", "agent_validity_known"}
    }
    before.update(**old_case)
    after.update(**case)
    old_result, new_result = before.compute(), after.compute()
    assert set(old_result) == {OLD_CPD, OLD_CES}
    for key, value in old_result.items():
        assert torch.equal(value, new_result[key]), key


def test_update_grouping_and_reset_preserve_expected_results() -> None:
    case = _case(87)
    grouped = _metric(case)
    separate = WOSACDistributionMetrics(prefix="val_closed", type_scale=[1.0] * 3)
    for scene in range(3):
        rows = case["agent_batch"] == scene
        separate.update(**{key: value[rows] for key, value in case.items()})
    group_result, separate_result = grouped.compute(), separate.compute()
    assert set(group_result) == set(separate_result)
    for key, value in group_result.items():
        assert torch.equal(value, separate_result[key]), key
    separate.reset()
    assert separate.compute() == {}
    separate.update(**case)
    for key, value in group_result.items():
        assert torch.equal(value, separate.compute()[key]), key


@pytest.mark.parametrize(
    ("field", "shape"),
    [
        ("agent_rollout_valid_mask", (9,)),
        ("agent_rollout_valid_mask", (8, 4)),
        ("agent_rollout_valid_mask", (9, 5)),
        ("agent_validity_known", (9, 1)),
        ("agent_validity_known", (8,)),
    ],
)
def test_malformed_new_mask_shapes_fail(field: str, shape: tuple[int, ...]) -> None:
    case = _case(88)
    case[field] = torch.ones(shape, dtype=torch.bool)
    with pytest.raises(ValueError):
        _metric(case)


def test_tensor_inputs_rng_gradients_and_checkpoint_state_are_unchanged() -> None:
    case = _case(89)
    case["pred_traj"].requires_grad_(True)
    original = {key: value.detach().clone() for key, value in case.items()}
    model = torch.nn.Linear(2, 2)
    model.metric = WOSACDistributionMetrics(prefix="val_closed", type_scale=[1.0] * 3)
    checkpoint_before = {
        key: value.clone() for key, value in model.state_dict().items()
    }
    # Constructing the model consumes RNG; the metric itself must not.
    rng_state = torch.random.get_rng_state().clone()
    model.metric.update(**case)
    result = model.metric.compute()
    assert torch.equal(rng_state, torch.random.get_rng_state())
    assert case["pred_traj"].grad is None
    assert all(not value.requires_grad for value in result.values())
    for key, value in case.items():
        assert torch.equal(value.detach(), original[key]), key
    checkpoint_after = model.state_dict()
    assert set(checkpoint_before) == set(checkpoint_after)
    for key, value in checkpoint_before.items():
        assert torch.equal(value, checkpoint_after[key]), key


def test_single_rollout_and_empty_agents_do_not_emit_fake_scores() -> None:
    case = _case(90, rollouts=1)
    assert _metric(case).compute() == {}
    empty = {key: value[:0] for key, value in _case(91).items()}
    assert _metric(empty).compute() == {}


def _batch(case: dict) -> dict:
    agents = case["pred_traj"].shape[0]
    return {
        "agent": {
            "id": torch.arange(agents),
            "type": case["agent_type"],
            "batch": case["agent_batch"],
            "position": torch.cat([torch.zeros(agents, 2, 2), case["gt_traj"]], dim=1),
            "valid_mask": torch.cat(
                [
                    case["agent_valid_mask"][:, None].expand(-1, 2),
                    case["gt_valid_mask"],
                ],
                dim=1,
            ),
        },
        "tfrecord_path": ["scene-0", "scene-1", "scene-2"],
    }


def test_batch_model_forwarding_selection_and_duplicate_guard() -> None:
    case = _case(94)
    data = _batch(case)
    model = SimpleNamespace(
        trainer=SimpleNamespace(state=SimpleNamespace(fn="validate"), testing=False),
        num_historical_steps=2,
        wosac_distribution_metrics=WOSACDistributionMetrics(
            prefix="val_closed", type_scale=[1.0] * 3
        ),
        test_wosac_distribution_metrics=WOSACDistributionMetrics(
            prefix="test", type_scale=[1.0] * 3
        ),
    )
    flags = {
        key: case[key] for key in ("agent_rollout_valid_mask", "agent_validity_known")
    }
    update = METRICS["update_wosac_distribution_metric_from_model"]
    update(model, data, case["pred_traj"], **flags)
    actual = model.wosac_distribution_metrics.compute()
    expected = _metric(case).compute()
    assert set(actual) == set(expected)
    for key, value in expected.items():
        assert torch.equal(value, actual[key]), key
    # The same batch and tensor must not enter epoch statistics twice.
    update(model, data, case["pred_traj"], **flags)
    assert (
        float(model.wosac_distribution_metrics.compute()[f"{VCPD}/scenario_count"]) == 3
    )
    model.trainer.testing = True
    model.trainer.state.fn = "test"
    update(model, data, case["pred_traj"], **flags)
    test_result = model.test_wosac_distribution_metrics.compute()
    assert "test/WOSAC-V-CPD/value" in test_result
    assert "test/WOSAC-CES/value" not in test_result
    assert (
        float(model.wosac_distribution_metrics.compute()[f"{VCPD}/scenario_count"]) == 3
    )


def _validation_methods() -> dict:
    """Execute actual hook bodies without importing the full GPU model stack."""
    source_path = Path(__file__).resolve().parents[2] / "src/models/smart_flow.py"
    module = ast.parse(source_path.read_text(encoding="utf-8"))
    model_class = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "SMARTFlow"
    )
    methods = [
        node
        for node in model_class.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"validation_step", "_update_closed_loop_metric_states"}
    ]
    namespace = {
        "Tensor": torch.Tensor,
        "update_wosac_distribution_metric_from_model": METRICS[
            "update_wosac_distribution_metric_from_model"
        ],
    }
    exec(
        compile(ast.Module(body=methods, type_ignores=[]), str(source_path), "exec"),
        namespace,
    )
    return namespace


def test_validation_hooks_collect_then_forward_and_clear_unscored_flags() -> None:
    case, calls = _case(95), []
    flags = {
        key: case[key] for key in ("agent_rollout_valid_mask", "agent_validity_known")
    }

    def score(**kwargs):
        calls.append(kwargs)
        return flags

    generator = SimpleNamespace(encode_map=lambda _: "map-feature")
    model = SimpleNamespace(
        trainer=SimpleNamespace(state=SimpleNamespace(fn="validate"), testing=False),
        num_historical_steps=2,
        wosac_distribution_metrics=WOSACDistributionMetrics(
            prefix="val_closed", type_scale=[1.0] * 3
        ),
        _get_eval_generator=lambda: generator,
        token_processor=lambda _: ("map", "agent-features"),
        _run_closed_loop_rollouts=lambda **_: (
            case["pred_traj"],
            torch.zeros_like(case["pred_traj"][..., 0]),
            torch.zeros_like(case["pred_traj"][..., 0]),
            None,
        ),
        _should_compute_closed_loop_minade=lambda: False,
        val_open_loop=False,
        n_vis_batch=0,
        global_rank=1,
        _scorer_batch_count=1,
        sim_agents_submission=SimpleNamespace(is_active=False),
        sim_agents_metrics=SimpleNamespace(update_from_prediction_tensors=score),
    )
    methods = _validation_methods()
    model._update_closed_loop_metric_states = MethodType(
        methods["_update_closed_loop_metric_states"], model
    )
    step = MethodType(methods["validation_step"], model)
    step(_batch(case), 0)
    assert len(calls) == 1 and calls[0]["return_vehicle_validity"] is True
    assert calls[0]["rollout_xy"] is case["pred_traj"]
    assert model._last_vehicle_validity is flags
    first = model.wosac_distribution_metrics.compute()
    expected = _metric(case).compute()
    for key, value in expected.items():
        assert torch.equal(first[key], value), key
    # A later batch outside the official scorer scope must not reuse flags.
    second_batch = _batch(case)
    step(second_batch, 1)
    assert len(calls) == 1
    assert model._last_vehicle_validity is None
    second = model.wosac_distribution_metrics.compute()
    assert float(second[f"{VCPD}/scenario_count"]) == 3.0
    assert float(second[f"{VCPD}/scenario_coverage"]) == 0.5
