#!/usr/bin/env bash
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT_PATH=${1:?"Usage: scripts/training/road_flow_finetune.sh /path/to/flow_pretrained.ckpt [extra Hydra args...]"}
shift || true

cd "$REPO_ROOT"
"${PYTHON:-python}" -m src.entrypoints.run \
  experiment=road_flow \
  ckpt_path="${CKPT_PATH}" \
  "$@"
