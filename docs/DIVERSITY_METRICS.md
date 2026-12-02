<!-- Flow-ERD; Copyright (c) 2026 NAVER LABS Corp.; CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/) -->
<!-- SPDX-License-Identifier: CC-BY-NC-SA-4.0 -->

# Diversity metrics

Closed-loop validation logs CPD, CES and **vehicle-gated V-CPD**. Run
`./scripts/evaluation/evaluate.sh --online` to view them in W&B.

## Definition used for the rebuttal measurements

CPD retains its existing pooled agent-time normalization and fixed type scales
`[22.3461620418, 4.5793447978, 18.5374388830]` (vehicle, pedestrian, cyclist).
For each unordered rollout pair, V-CPD zeros an individual vehicle's squared
displacement contribution if that vehicle is invalid in either rollout.
Pedestrian and cyclist contributions remain unchanged. Agent-time counts,
rollout-pair counts and scenario averaging retain the original CPD denominators.
Contributions are zeroed **before** the pair distance's square root.

A vehicle is invalid when its rollout has either:

- A collision at a logged-valid future timestep, considering all current-valid
  simulated tracks, including pedestrians and cyclists.
- An on/off-road status change between originally adjacent logged-valid times,
  including the transition from the current state to the first future state.
  Positive signed road distance means off-road. A vehicle remaining off-road
  throughout is not invalid merely for that status.

The measured rebuttal definition is the vehicle-only gate from the original
development commit `6ed2718c7f599fb77da749bedb6d7f1615cf501b` (2026-08-20),
with `--gates veh`. It preserves the legacy pooled normalization; the manuscript's
type-wise normalization notation should not be used to reproduce these measurements.

## Logged values and evaluation coverage

| Log suffix | Meaning |
| --- | --- |
| `WOSAC-CPD/value` | Original CPD over all eligible rollout scenarios |
| `WOSAC-CES/value` | Original CES where future GT is available |
| `WOSAC-V-CPD/value` | Vehicle-gated CPD over scenarios with known validity |
| `WOSAC-V-CPD/CPD_reference` | Ungated CPD on exactly the V-CPD-scored scenarios |
| `WOSAC-V-CPD/scenario_count` | Number of V-CPD-scored scenarios |
| `WOSAC-V-CPD/scenario_coverage` | Their fraction of the CPD-eligible scenarios |

Logs use the existing validation prefix. Vehicle validity is obtained alongside
WOSAC scoring, subject to the existing scorer-batch limit. A scenario is scored
only when validity is known for its CPD population and all required collision
neighbors are present. Therefore compare V-CPD to `CPD_reference`, not to a CPD
value from a larger evaluation cohort. V-CPD is no greater than that reference.
When no scenario has known validity, V-CPD fields are absent rather than zero.

The addition changes neither training objectives nor CPD, CES or RMM formulas.
Submission-only evaluation retains its existing CPD path. Metric states reset at
epoch boundaries and are synchronized across distributed validation workers.

## Verification record (2026-10-13)

- Full CPU regression suite on an isolated checkout: 311 passed,
  five skipped (three export-only checks, the opt-in official-scorer comparison,
  and one CUDA-only test). All V-CPD tests ran and passed.
- Independent legacy comparison: 200 randomized fixed/inferred-scale runs,
  with all 332 original CPD/CES output tensors bit-identical.
- Actual WOMD CPU checks: one validation scene, eight tracks, three rollouts;
  position perturbations and forced collisions. The full RMM output dictionaries
  and all 17 accumulated state fields were identical with/without validity
  collection; input tensors and Torch RNG state were unchanged.
- Regression tests cover vehicle-only gating, original denominators, geometry,
  ID alignment, unknown coverage, validation forwarding and checkpoint state.
  Two-worker CPU Gloo tests exercise empty/unknown workers, repeated computation,
  reset and uniform-GT aggregation.
- The full-model GPU evaluation path was not rerun for this addition. CPU checks
  use PyTorch 2.4.1 and TorchMetrics 1.4.1; existing training was not interrupted.

Run dataset-free checks with `make test`. In the installed WOMD environment,
run `python -m pytest -q tests/test_vcpd_validity.py tests/test_wosac_distribution_metrics.py`
for geometry and distributed aggregation checks.
