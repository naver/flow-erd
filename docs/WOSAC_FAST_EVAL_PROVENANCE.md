# GPU WOSAC Evaluator

`src/metrics/wosac_scorer.py` is a NAVER-authored PyTorch implementation of the
public Waymo Open Dataset Sim Agents metric:

- Metric definition, configuration files and reference values: https://github.com/waymo-research/waymo-open-dataset/tree/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/wdl_limited/sim_agents_metrics
- License of this file: CC BY-NC-SA 4.0, like the other NAVER-authored files. No
  Waymo source line is copied. The Waymo configuration files it reads keep
  Waymo's BSD-3-Clause notice (`licenses/WAYMO_WOSAC_LICENSE`) and the patent
  terms Waymo published with them (`licenses/WAYMO_WOSAC_PATENTS`).
- Implementation: GPU-native PyTorch implementation by NAVER LABS Corp.

No TrajTok source file is distributed or imported. The official Waymo package
is retained as an independent CPU oracle in
`tools/compare_fast_wosac_metric.py`.

## Equivalence Gate

The previous evaluator and this implementation processed 32 deterministic
rollouts on four disjoint sets of 1,792 WOMD validation scenarios:

| Set | Previous mean RMM | Current mean RMM | Mean RMM difference | Maximum scenario RMM difference | Throughput |
|---|---:|---:|---:|---:|---:|
| 0 | `0.8311642614` | `0.8311642670` | `5.59e-9` | `1.37e-6` | `2.34x` |
| 1 | `0.8328921778` | `0.8328921845` | `6.72e-9` | `1.61e-6` | `2.55x` |
| 2 | `0.8324895154` | `0.8324895203` | `4.89e-9` | `5.36e-7` | `2.50x` |
| 3 | `0.8319959195` | `0.8319959258` | `6.22e-9` | `1.55e-6` | `2.36x` |

Across all 7,168 unique scenarios, the combined mean RMM difference was
`5.85e-9` and the maximum single-scenario RMM difference was `1.61e-6`, both
below the `1e-5` gate. An isolated 32-scenario A100 measurement took `5.28 s`
instead of `11.01 s` (`2.08x` throughput). Three direct comparisons against the
official Waymo CPU evaluator had a maximum field difference of `3.58e-7`, below
the enforced `1e-6` oracle threshold.
