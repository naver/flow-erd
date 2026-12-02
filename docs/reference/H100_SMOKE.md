# H100 Smoke Validation

Validated on 2026-07-14 with one node containing eight NVIDIA H100 80 GB GPUs.
This record checks release plumbing and numerical finiteness. It is not a
benchmark result because each workflow uses only a tiny deterministic cache.

## Environment and Data

| Check | Result |
|---|---|
| Fresh `scripts/environment/setup.sh --dev` environment | Passed |
| Strict dependency doctor | Passed |
| Reference cache counts | 486,995 train / 44,097 validation / 44,920 test |
| Raw TFRecord to SMART cache smoke | Passed for one validation scenario |
| Token and checkpoint checksums | Passed |
| Minimal control-decoding demo | PNG and JSON generated |

## CUDA Workflows

| Workflow | Topology | Smoke observation |
|---|---:|---|
| AFM pretraining | 8 ranks | One batch, 24 s, finite loss `1.34298` |
| ERD fine-tuning | 8 ranks | One batch, 16 s, finite loss `0.00114` |
| Closed-loop evaluation | 8 ranks | 8 scenes in 12 s; RMM `0.820459`, CPD `0.122891`, CES `0.136714` |
| WOSAC generation | 8 ranks | Archive verifier passed: 5 valid scenes, 2 rollouts, 80 steps |

No CUDA OOM, NCCL failure, traceback, NaN, or residual GPU process was found.
The archive smoke uses two rollouts to keep runtime short; the canonical full
workflow enforces 32 rollouts and 44,920 test scenarios.

## Fresh-Environment Execution

The newly installed environment independently completed one closed-loop GPU
evaluation batch, one raw-data conversion, the visualization demo, and WOSAC
archive generation plus verification. This confirms that the smoke results do
not depend on an already activated development environment.
