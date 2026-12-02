#!/usr/bin/env bash
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WOMD_ROOT="$REPO_ROOT/data/womd_scenarios"
BUCKET_ROOT="gs://waymo_open_dataset_motion_v_1_3_0/uncompressed/scenario"

command -v gcloud >/dev/null 2>&1 || {
  echo "Google Cloud CLI is required: https://cloud.google.com/sdk/docs/install" >&2
  exit 1
}

ACCOUNT="$(gcloud auth list --filter='status:ACTIVE' --format='value(account)')"
[[ -n "$ACCOUNT" ]] || {
  echo "No Google Cloud account is active. Run: gcloud auth login" >&2
  exit 1
}

mkdir -p "$WOMD_ROOT"
for split in training validation testing; do
  echo "Downloading WOMD $split..."
  gcloud storage rsync --recursive \
    "$BUCKET_ROOT/$split" \
    "$WOMD_ROOT/$split"
done

for split in training validation testing; do
  [[ -n "$(find "$WOMD_ROOT/$split" -type f -print -quit)" ]] || {
    echo "WOMD $split download is empty." >&2
    exit 1
  }
done

echo "WOMD_ROOT=$WOMD_ROOT"
