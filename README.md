<div align="center">

# Flow-ERD: Agent-type Aware Flow Matching with Entropy-Regularized Distillation for Diverse Traffic Simulation

<p>
<a href="https://arxiv.org/abs/2607.06957"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg" alt="Paper"></a>
<a href="https://seulbinhwang.github.io/flow-erd-project-page/"><img src="https://img.shields.io/badge/Project-Website-blue" alt="Project Page"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey" alt="License"></a>
</p>

<p>🥇 <strong>Ranked #1 on the <img src="https://waymo.com/favicon.png" alt="Waymo logo" width="20" height="20"> Waymo Open Sim Agents Challenge (WOSAC) test leaderboard.</strong></p>

<p><em>IEEE Robotics and Automation Letters (RA-L)</em></p>
<p><em>Will be presented at ICRA 2027</em></p>

<p>
<a href="https://seulbinhwang.github.io/">Seulbin Hwang</a><sup>1 *</sup>,
<a href="https://umkiyoung.github.io/">Kiyoung Om</a><sup>1 *</sup>,
Daejung Kim<sup>1</sup>,
Jinhan Lee<sup>1 †</sup>
</p>

<p>
<sup>1</sup> NAVER LABS Corp., Republic of Korea
<br>
<sub><strong><sup>*</sup> Equal contribution.</strong> &nbsp;&nbsp; <sup>†</sup> Corresponding author.</sub>
</p>

[![Flow-ERD demo preview at 0.5 seconds with a play button — click to play](docs/assets/hero_9scenes_0p5s_play.png)](https://seulbinhwang.github.io/flow-erd-project-page/static/videos/hero_9scenes.mp4?v=4)

**[▶ Click the image to play the demo video](https://seulbinhwang.github.io/flow-erd-project-page/static/videos/hero_9scenes.mp4?v=4)**

</div>

## ✨ Overview

- **Purpose:** Official Flow-ERD implementation for realistic traffic simulation
  and the Waymo Open Sim Agents Challenge (WOSAC).
- **Input → output:** Map, traffic signals and ~1 second of agent history →
  8 seconds of future motion for vehicles, pedestrians and cyclists.
- **AFM (Agent-type aware Flow Matching):** Learns one shared control
  distribution while respecting each agent type's motion constraints.
- **ERD (Entropy-Regularized Distillation):** Fine-tunes AFM in closed loop
  while preserving rare and diverse traffic behavior.
- **Reproducible workflow:** From WOMD preparation through training and
  evaluation to verified WOSAC submission archives.

## ✨ Highlights

- **#1 test-set realism:** Flow-ERD achieves **0.7878 RMM**, ranking first in
  the reported <img src="https://waymo.com/favicon.png" alt="Waymo logo" width="20" height="20"> WOSAC test benchmark.
- **Top backbone kinematics:** AFM achieves a **0.4955 kinematic score**,
  outperforming the compared backbone methods without fine-tuning.
- **Leading realism–diversity frontier:**

  - **New diversity metrics:** We introduce **CPD (Cross-Pair Diversity)** for
    pure rollout spread, evaluated jointly with RMM via Pareto analysis.
    **V-CPD** measures vehicle-validity-gated diversity, excluding vehicle
    contributions with collisions or on/off-road status changes.
  - **Leading results:** AFM and Flow-ERD lead the **validation RMM–CPD Pareto
    frontier**. With entropy regularization (**β < 1**), Flow-ERD achieves the
    **highest V-CPD among reproduced baselines**, exceeding even their **pure CPD**.

## Full Pipeline

### 💻 System Requirements

Linux, Python 3.11 and CUDA 12.x are required. **8 H100 80 GB GPUs** are the
measurement reference, not a model requirement. **A100 GPUs** are also
supported; configure GPU count through the core entry point
(`trainer.devices=N`, matching torchrun `--nproc_per_node=N`) and adjust batch
sizes to memory. The convenience scripts below use the eight-GPU reference setup,
including label preparation (`FLOWERD_ALLOW_NONREFERENCE_GPU=1` for non-H100).
The pinned environment supports up to Hopper; Blackwell needs newer dependencies.

### 🛠️ Set Up the Environment

Install [Miniforge](https://github.com/conda-forge/miniforge#install), then clone
the repository and create its Conda environment once:

```bash
git clone https://github.com/naver/flow-erd.git
cd flow-erd
./scripts/environment/setup.sh
conda activate flow-erd
```

For script options and optional verification, see [scripts/README.md](scripts/README.md).

### 📦 Prepare Assets and WOMD

1. **Enable WOMD access.** Waymo hosts WOMD in Google Cloud Storage. Sign in at
   the [Waymo download page](https://waymo.com/open/download/), accept the
   terms, and select **Motion Dataset v1.3.0**.

2. **Install and sign in to Google Cloud.** Install the
   [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), then run this
   from the cloned `flow-erd` directory using the same Google account:

```bash
gcloud auth login
```

This authenticates the Google account that accepted the Waymo terms. On a
remote server without a browser, run
`gcloud auth login --no-launch-browser` instead.

3. **Download WOMD scenarios.** This copies the training, validation, and
   testing scenarios from Waymo storage to `data/womd_scenarios` inside the
   clone. The three splits total about 492 GiB (training 424 GiB, validation
   38 GiB, testing 30 GiB), and the cache that step 5 adds needs roughly
   another 300 GB before its GPU-built label files, so keep the clone on a
   disk with room for both. The script takes no options; to store the data on
   another disk, make `data/` a symlink before running it.

```bash
./scripts/data/download_womd.sh
```

If the download is interrupted, run the same command again; files that are
already complete are skipped. The download is complete when the final line
reports `WOMD_ROOT=...`.

4. **Download the required Flow-ERD map vocabulary.** This is separate from
   WOMD and is the only released asset required for the from-scratch pipeline
   below.

```bash
./scripts/assets/download_assets.sh
```

This release provides source code and instructions to download the SMART map
vocabulary directly from its pinned upstream. **Pretrained Flow-ERD checkpoints
will not be released due to internal company policy.** Train AFM and ERD with the
commands below, then evaluate your local checkpoints. The map vocabulary has
its own Apache-2.0 license and is separate from trained Flow-ERD model weights.

5. **Prepare Flow-ERD training data.** This converts each WOMD scenario into
   model-ready agent trajectories, road-map context, and traffic-light states.
   It also precomputes map-token assignments, future control-sequence labels
   for AFM/ERD, and scenario-size metadata for balanced batches. The
   conversion runs on CPU worker processes (`--workers`, default 8); the
   control-sequence labels are then built on the eight GPUs, so run this step
   on the training node.

```bash
./scripts/data/prepare_data.sh \
  --input-root "$PWD/data/womd_scenarios" \
  --output-root "$PWD/data/smart_cache"
```

With the default 8 workers the conversion handles a few scenarios per second,
so the full dataset takes about a day; pass `--workers N` to use more CPU
cores. Interrupting and re-running is safe because existing cache files are
reused. Preparation is complete when the last two lines report
`CACHE_MANIFEST=...` and `FLOWERD_CACHE_ROOT=...`.
See [docs/DATASET.md](docs/DATASET.md) for dataset details.

### 🧠 Pretrain AFM

```bash
./scripts/training/pretrain_afm.sh
```

Reference runtime: approximately **48 hours** for 64 epochs on one node with
8 NVIDIA H100 80 GB GPUs (`train_batch_size=20`).

The final line reports `CHECKPOINT=.../logs/public_pretrain/latest.ckpt`. This
stable local pointer is created automatically and always targets the newest
completed AFM run for the default task name.

### ✨ Fine-Tune with ERD

```bash
./scripts/training/finetune_erd.sh
```

Reference runtime: approximately **6 hours** for 16 epochs on one node with
8 NVIDIA H100 80 GB GPUs (`train_batch_size=48`, `train_fraction=0.5`).

No checkpoint argument is needed: the launcher loads
`logs/public_pretrain/latest.ckpt` automatically. For a fresh ERD run, the
pretrained AFM weights initialize the Generator, frozen teacher, and online
generated estimator together. The final line reports
`CHECKPOINT=.../logs/public_finetune/latest.ckpt`.

To fine-tune a different AFM checkpoint, pass `--checkpoint PATH`. The optional
`--estimator-checkpoint PATH` replaces only the online generated estimator and
is not part of the default from-scratch workflow.

### 📊 Evaluate

```bash
./scripts/evaluation/evaluate.sh
```

This automatically evaluates `logs/public_finetune/latest.ckpt` with
deterministic 32-rollout validation and reports RMM and its component metrics.
It also logs CPD, CES and vehicle-gated V-CPD; `--online` sends them to W&B.
See [metric definitions](docs/DIVERSITY_METRICS.md) for gating and scored coverage.
The canonical seeds and settings are documented in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

To render three scenarios during evaluation:

```bash
./scripts/evaluation/evaluate.sh \
  --limit-batches 1 --eval-batch-size 3 --rollouts 2 \
  --hydra-override model.model_config.n_vis_batch=1 \
  --hydra-override model.model_config.n_vis_scenario=3 \
  --hydra-override model.model_config.n_vis_rollout=1
```

Each scenario produces one `rollout_00.mp4`: a dark-realistic generated BEV
with an ego-view 3D inset and the model's current two-second prediction in both
views. Videos remain stored under the run's `videos/` directory and are also
uploaded to W&B when `--online` is used. Set
`model.model_config.vis_ghost_gt=true` only when a faint GT reference overlay
is desired.

### 📤 Build a WOSAC Archive

Provide the identity that Waymo should record in your submission. Repeat
`--author` for each team member.

```bash
./scripts/evaluation/build_wosac_archive.sh \
  --account-name "your-waymo-account@example.com" \
  --author "Your Name" \
  --affiliation "Your Institution"
```

Success ends with `WOSAC_ARCHIVE=.../sim_agents_2025_submission.tar.gz` after a
strict local verifier passes. Upload that archive through the official Waymo
challenge page; this repository never submits it automatically.

The automatic checkpoint chain uses the default task names. If you supply a
custom `--task-name` for any stage, pass that stage's reported `CHECKPOINT=...`
path to the next stage with `--checkpoint PATH`.

## Expected Results

| Model | RMM | Kinematic | Interactive | Map | minADE |
|---|---:|---:|---:|---:|---:|
| AFM | 0.7845 | 0.4955 | 0.8094 | 0.9178 | 1.3358 |
| Flow-ERD | **0.7878** | **0.5062** | **0.8110** | **0.9190** | **1.2721** |

These are WOSAC 2025 test results.

The table reports the paper's trained-model results. This code-only release
provides the training and evaluation recipes; your own run must be trained
before reproducing these experiments. Pass `--checkpoint PATH` to evaluate or
build a WOSAC archive from a compatible checkpoint you trained yourself.

## License

NAVER-authored code is released under [CC BY-NC-SA 4.0](LICENSE), a
non-commercial license, except where noted. Files derived from CAT-K are
instead under the [NVIDIA Source Code License for CAT-K](licenses/NVIDIA_CATK_LICENSE)
and may be used for research or evaluation purposes only. See
[NOTICE](NOTICE) for third-party sources and licenses, and
[install/requirements.txt](install/requirements.txt) for dependency versions
and license links.

**The WOMD-based workflow is for non-commercial research and evaluation only,
not commercial products or services (including TEAM NAVER).** The
[Waymo Dataset License Agreement](licenses/WAYMO_DATASET_LICENSE) and
[Sim Agents patent terms](licenses/WAYMO_WOSAC_PATENTS) apply separately from
source-code licenses.

**Waymo Open Dataset attribution.** This software was made using the Waymo Open
Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for
Non-Commercial Use, available at [waymo.com/open/terms](https://waymo.com/open/terms),
and your access and use of such work are governed by the terms and conditions
therein.

**Demo image.** The demo preview image
([docs/assets/hero_9scenes_0p5s_play.png](docs/assets/hero_9scenes_0p5s_play.png))
and its play-button overlay
([docs/assets/hero_9scenes_play_overlay.svg](docs/assets/hero_9scenes_play_overlay.svg))
were made by the Flow-ERD authors and are distributed under CC BY-NC-SA 4.0.
The preview image shows a Flow-ERD simulation on a Waymo Open Dataset scene.
This image was made using the Waymo Open Dataset, provided by Waymo LLC under
the Waymo Dataset License Agreement for Non-Commercial Use, available at
[waymo.com/open/terms](https://waymo.com/open/terms), and your access and use
of such work are governed by the terms and conditions therein.

**Waymo logo.** The Waymo logo shown in this README is a trademark of Waymo
LLC. It is loaded from waymo.com only to identify the Waymo Open Sim Agents
Challenge. It is not part of this repository and is not covered by any
license in it. Flow-ERD is not affiliated with, sponsored by, or endorsed by
Waymo LLC.

No pretrained checkpoints or WOMD data are included; see the
[code-only release scope](docs/MODEL_CARDS.md).

## Acknowledgments

This research was supported by a grant (code RS-2023-00233952) from the R&D
Program funded by the Ministry of Land, Infrastructure and Transport of the
Korean government.

## Citation

If you use Flow-ERD in academic work, please cite ([BibTeX](CITATION.bib)):

```bibtex
@misc{hwangom2026flowerd,
  title         = {Flow-ERD: Agent-type Aware Flow Matching with Entropy-Regularized
                   Distillation for Diverse Traffic Simulation},
  author        = {Hwang, Seulbin and Om, Kiyoung and Kim, Daejung and Lee, Jinhan},
  year          = {2026},
  eprint        = {2607.06957},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2607.06957},
  url           = {https://arxiv.org/abs/2607.06957}
}
```

See [CITATION.cff](CITATION.cff) for software metadata and the preferred paper citation.
