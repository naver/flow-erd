#!/usr/bin/env bash
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${WOMD_INPUT_ROOT:?Set WOMD_INPUT_ROOT to the directory containing WOMD split folders.}"
OUTPUT_ROOT="${FLOWERD_CACHE_ROOT:-$REPO_ROOT/data/smart_cache}"
exec "$REPO_ROOT/scripts/data/prepare_data.sh" \
  --input-root "$WOMD_INPUT_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  "$@"
