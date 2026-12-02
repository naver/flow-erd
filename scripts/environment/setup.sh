#!/usr/bin/env bash
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ENV="${FLOWERD_CONDA_ENV:-flow-erd}"
PYG_FLAVOR="${PYG_FLAVOR:-cu121}"
INSTALL_DEV=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) CONDA_ENV="$2"; shift 2 ;;
    --pyg-flavor) PYG_FLAVOR="$2"; shift 2 ;;
    --dev) INSTALL_DEV=1; shift ;;
    -h|--help)
      echo "Usage: scripts/environment/setup.sh [--name ENV] [--pyg-flavor cu121|cu124|cpu] [--dev]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

command -v conda >/dev/null 2>&1 || {
  echo "Conda is required. Install Miniforge before running this script." >&2
  exit 1
}
[[ "$CONDA_ENV" =~ ^[A-Za-z0-9_.-]+$ ]] || {
  echo "Invalid Conda environment name: $CONDA_ENV" >&2
  exit 2
}
case "$PYG_FLAVOR" in
  cu121|cu124|cpu) ;;
  *) echo "Unsupported PyG flavor: $PYG_FLAVOR" >&2; exit 2 ;;
esac

if ! conda env list | awk '{print $1}' | grep -Fxq "$CONDA_ENV"; then
  conda create --yes --name "$CONDA_ENV" --override-channels \
    --channel conda-forge python=3.11 pip
fi
conda run --name "$CONDA_ENV" python -c \
  'import sys; raise SystemExit(sys.version_info[:2] != (3, 11))' || {
  echo "Conda environment '$CONDA_ENV' must use Python 3.11." >&2
  exit 1
}

CONDA_RUN=(conda run --no-capture-output --name "$CONDA_ENV")
"${CONDA_RUN[@]}" python -m pip install --upgrade pip setuptools wheel
"${CONDA_RUN[@]}" python -m pip install -r "$REPO_ROOT/install/requirements.txt"
"${CONDA_RUN[@]}" python -m pip install torch_geometric==2.8.0
"${CONDA_RUN[@]}" python -m pip install torch_scatter==2.1.2 torch_cluster==1.6.3 \
  -f "https://data.pyg.org/whl/torch-2.4.0+${PYG_FLAVOR}.html"
"${CONDA_RUN[@]}" python -m pip install --no-deps waymo-open-dataset-tf-2-12-0==1.6.7
if [[ "$INSTALL_DEV" == 1 ]]; then
  "${CONDA_RUN[@]}" python -m pip install -r "$REPO_ROOT/install/requirements-dev.txt"
fi

"${CONDA_RUN[@]}" python "$REPO_ROOT/scripts/internal/doctor.py" --strict-dependencies
echo "Flow-ERD environment is ready. Activate it with: conda activate $CONDA_ENV"
