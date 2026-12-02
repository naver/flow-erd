# Dataset and Cache Preparation

## Terms

Flow-ERD does not redistribute the Waymo Open Motion Dataset (WOMD). Obtain WOMD
from the official source and accept the applicable Waymo terms before use. The
generated cache remains derived from WOMD and must be handled under those terms.

## Input Layout

Point `--input-root` at a directory with this structure:

```text
womd_scenarios/
├── training/
│   └── *.tfrecord*
├── validation/
│   └── *.tfrecord*
└── testing/
    └── *.tfrecord*
```

Each input file may contain multiple scenarios. File names are sorted before
processing so `--max-files N` always selects the same prefix.

## Conversion

```bash
./scripts/data/prepare_data.sh \
  --input-root /datasets/womd_scenarios \
  --output-root "$PWD/data/smart_cache" \
  --workers 16
```

The resulting layout is:

```text
data/smart_cache/
├── training/*.pkl
├── validation/*.pkl
├── testing/*.pkl
├── validation_tfrecords_splitted/*.tfrecords
├── flow_target_sidecars/<afm-fingerprint>/*.pt
├── flow_target_sidecars/<afm-fingerprint>/manifest.json
├── flow_target_sidecars/<erd-fingerprint>/*.pt
├── flow_target_sidecars/<erd-fingerprint>/manifest.json
└── .flow_erd_metadata/training_memory_balance_v1.pt
```

The reference WOMD release contains 486,995 training, 44,097 validation, and
44,920 testing scenarios. Validation TFRecords are retained per scenario for
the official metrics. Existing cache files are reused, which makes interrupted
preprocessing safe to resume.

Cache preparation also records lightweight per-scenario agent and map counts.
Training always uses these counts to assemble memory-balanced batches. The
metadata is independent of batch size and GPU count; only the inexpensive batch
plan is rebuilt when those runtime settings change.

The same command stores configuration-independent 10 Hz continuous-agent
context directly in each SMART cache sample. If it encounters cache files from
an older release, it upgrades them atomically and resumes without re-decoding
WOMD.

## Flow Target Sidecars

Control-target construction is accelerator intensive. The same canonical
`scripts/data/prepare_data.sh` command automatically launches exactly eight
H100 workers and generates both AFM and ERD sidecars for every cached training
scenario. There is no partial sidecar mode or selectable GPU topology.
`--workers` controls only the CPU processes used to decode WOMD and build cache
files.

AFM pretraining and ERD fine-tuning each resolve their compatible sidecars
directly from the cache root. Sidecars contain only configuration-dependent
map-vocabulary assignments and Flow targets; deterministic agent context lives
in the main cache. Sidecars are fingerprinted from the map-token vocabulary,
control configuration, and target-mask behavior; missing or incompatible data
fails closed instead of silently supplying stale labels.

## Validation

```bash
./scripts/environment/doctor.sh --workflow pretrain \
  --cache-root "$PWD/data/smart_cache"
./scripts/environment/doctor.sh --workflow wosac \
  --cache-root "$PWD/data/smart_cache" \
  --checkpoint logs/public_finetune/latest.ckpt
```

The cache path can be exported once as `FLOWERD_CACHE_ROOT` or supplied to each
workflow with `--cache-root`.
