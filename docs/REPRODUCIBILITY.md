# Reproducibility Guide

## Fixed Inputs

| Item | Reference value |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.4.1 |
| Default seed | 817 |
| Closed-loop rollouts | 32 |
| Flow integration steps | 16, Euler |
| Model weights | Train locally; pretrained checkpoints are not distributed |

Token files and their source commits are pinned in `assets/manifest.json`.
Every canonical launcher records its full command in
`logs/<task-name>/launch_command.txt`.

The README's default pipeline is self-contained: AFM writes
`logs/public_pretrain/latest.ckpt`, and ERD initializes its Generator, frozen
teacher, and online estimator from that local AFM checkpoint. Pass
`--checkpoint PATH` to use your own compatible model checkpoint. For a
different online-estimator initialization, pass your own compatible estimator
with `--estimator-checkpoint PATH`.

## Determinism

Python, NumPy, PyTorch, and worker seeds originate from the global `seed` Hydra
value. Validation sampling uses the single
`model.model_config.validation_seed` value, fixed to `4` in the canonical
configuration. Evaluation also uses stateless closed-loop sampling, stable
top-k tie breaking, fixed metric bins, and fixed scene counts. PyTorch strict
deterministic algorithms remain disabled to preserve the validated fast
evaluation path.

## Waymo Package Metadata

The Waymo 1.6.7 wheel is installed with `--no-deps` intentionally. Its package
metadata pins an older general-purpose analysis stack that conflicts with the
runtime versions used and validated by Flow-ERD.
`scripts/environment/doctor.sh` verifies the complete execution subset used
here, including TensorFlow, JAX, Waymo, PyTorch, and PyG. A plain `pip check`
may still list unused Waymo visualization and analysis extras; the
preprocessing, evaluation, and archive smoke tests are the compatibility checks
for this repository.

## Expected Results

The WOSAC 2025 test reference is:

| Model | RMM | Kinematic | Interactive | Map | minADE |
|---|---:|---:|---:|---:|---:|
| AFM backbone | 0.7845 | 0.4955 | 0.8094 | 0.9178 | 1.3358 |
| Flow-ERD | 0.7878 | 0.5062 | 0.8110 | 0.9190 | 1.2721 |

Leaderboard values are service-side results and are not exact local regression
targets. Local smoke tests should instead satisfy these invariant markers:

- all requested DDP ranks initialize;
- model weights load without missing or unexpected tensors;
- one training or evaluation batch completes with finite outputs;
- no CUDA OOM, NCCL, traceback, or NaN is emitted;
- a WOSAC smoke archive passes the bundled structural verifier;
- the full test archive contains 44,920 scenarios, 32 rollouts per scenario,
  and 80 simulation steps per trajectory.

The measured public-release smoke record is available in
[`docs/reference/H100_SMOKE.md`](reference/H100_SMOKE.md).

## Canonical Hardware

The public workflows are fixed to one node with eight NVIDIA H100 80 GB GPUs
and eight DDP ranks. Batch sizes are per GPU, so the effective global batch is
`8 * batch_size * accumulate_grad_batches`. This fixed topology preserves the
validated optimization and evaluation recipes and avoids implicit world-size
or learning-rate changes. Use `--config-only` before a full run and `--smoke`
to verify the environment and memory envelope.
