#!/usr/bin/env bash
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
#
# Export the committed release tree as a single history-free commit.
#
# The published repository starts from a single commit that already contains
# every license notice. This script copies the tree of the current HEAD into a
# fresh repository with exactly one commit, then runs the release audits in
# that copy.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
OUTPUT=""
BRANCH="main"
MESSAGE="Flow-ERD public release"
AUTHOR=""
ALLOW_PERSONAL_URL=0
RUN_CI=0
# Files that exist for the internal review and must not reach the public tree.
# The portable policy works without a private pattern module. Review evidence
# stays in review copies and is excluded from public copies by default.
EXCLUDE_SET="EXPORT_EXCLUDED"
load_excluded() {
  local excluded
  excluded="$("$PYTHON" - "$REPO_ROOT" "$EXCLUDE_SET" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from scripts.internal import publication_policy
print("\n".join(getattr(publication_policy, sys.argv[2])))
PY
)"
  REVIEW_DOCS=()
  while IFS= read -r line; do
    [[ -n "$line" ]] && REVIEW_DOCS+=("$line")
  done <<< "$excluded"
  # The loop ends on a failing read, which is how an empty list looks. Under
  # set -e that status would end the script, and an empty list is exactly the
  # normal case in an already-exported tree.
  return 0
}
REVIEW_DOCS=()

usage() {
  cat <<'EOF'
Usage: scripts/internal/export_public_snapshot.sh --output DIR [options]

  --output DIR            empty or missing directory for the new repository
  --branch NAME           branch name in the new repository (default: main)
  --message TEXT          commit message (default: "Flow-ERD public release")
  --author "Name <mail>"  commit author for the single public commit (required;
                          this is the only author the public repository shows)
  --run-ci                run "make ci" inside the export before reporting OK
  --include-review-docs   keep the internal review files in the export. They
                          are dropped by default; pass this only if the review
                          team asks for them in the public repository. See
                          scripts/internal/publication_policy.py
  --exclude-review-docs   accepted for compatibility; this is the default
  --for-review            build a review copy instead of the public one: the
                          review documents stay in
  --allow-personal-url    do not fail when files still name the personal
                          repository (run scripts/internal/set_public_repo.py
                          first in the normal flow)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) OUTPUT="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --message) MESSAGE="$2"; shift 2 ;;
    --author) AUTHOR="$2"; shift 2 ;;
    --run-ci) RUN_CI=1; shift ;;
    --exclude-review-docs) EXCLUDE_SET="EXPORT_EXCLUDED"; shift ;;
    --for-review) EXCLUDE_SET="REVIEW_COPY_EXCLUDED"; shift ;;
    --include-review-docs) EXCLUDE_SET="REVIEW_COPY_EXCLUDED"; shift ;;
    --allow-personal-url) ALLOW_PERSONAL_URL=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$OUTPUT" ]]; then
  echo "--output DIR is required" >&2
  exit 2
fi
if [[ -z "$AUTHOR" ]]; then
  echo "--author \"Name <mail>\" is required so that the public commit does not" >&2
  echo "inherit a personal git identity" >&2
  exit 2
fi
if [[ -e "$OUTPUT" && -n "$(ls -A "$OUTPUT")" ]]; then
  echo "output directory is not empty: $OUTPUT" >&2
  exit 2
fi

if [[ -n "$(git -C "$REPO_ROOT" status --porcelain)" ]]; then
  echo "warning: working tree has uncommitted changes; exporting HEAD only" >&2
fi

load_excluded
SOURCE_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD)"
mkdir -p "$OUTPUT"
OUTPUT="$(cd "$OUTPUT" && pwd)"

# Copy the committed tree without any .git metadata.
git -C "$REPO_ROOT" archive --format=tar HEAD | tar -x -C "$OUTPUT"

if [[ "${#REVIEW_DOCS[@]}" -gt 0 ]]; then
  for doc in "${REVIEW_DOCS[@]}"; do
    rm -f "$OUTPUT/$doc"
  done
  "$PYTHON" - "$OUTPUT/licenses/license_manifest.json" "${REVIEW_DOCS[@]}" <<'EOF'
import json
import sys

manifest_path = sys.argv[1]
removed = set(sys.argv[2:])
with open(manifest_path, encoding="utf-8") as handle:
    manifest = json.load(handle)
for component in manifest["components"].values():
    component["files"] = [
        path for path in component.get("files", []) if path not in removed
    ]
with open(manifest_path, "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
EOF
fi

git -C "$OUTPUT" init -q -b "$BRANCH"
git -C "$OUTPUT" add -A
AUTHOR_NAME="${AUTHOR%% <*}"
AUTHOR_MAIL="${AUTHOR##*<}"
AUTHOR_MAIL="${AUTHOR_MAIL%>}"
git -C "$OUTPUT" -c user.name="$AUTHOR_NAME" -c user.email="$AUTHOR_MAIL" \
  commit -q --author="$AUTHOR" -m "$MESSAGE"

echo "exported $SOURCE_COMMIT as one commit on branch $BRANCH in $OUTPUT"
echo "author: $(git -C "$OUTPUT" log -1 --format='%an <%ae>')"

# The export must pass the same gates as the review branch.
(cd "$OUTPUT" && "$PYTHON" scripts/internal/audit_release.py --strict --code-only)
(cd "$OUTPUT" && "$PYTHON" scripts/internal/check_licenses.py)
if [[ "$ALLOW_PERSONAL_URL" -eq 0 ]]; then
  # Verify exactly the committed tree that will be handed over, not possibly
  # different uncommitted URL edits in the source checkout.
  (cd "$OUTPUT" && "$PYTHON" scripts/internal/set_public_repo.py --check)
fi

if [[ "$RUN_CI" -eq 1 ]]; then
  # Hand over the same interpreter the audits above used; the Makefile default
  # is "python", which need not be the one that has the test dependencies.
  (cd "$OUTPUT" && make ci PYTHON="$PYTHON")
fi

COUNT="$(git -C "$OUTPUT" rev-list --count HEAD)"
if [[ "$COUNT" != "1" ]]; then
  echo "expected exactly one commit, found $COUNT" >&2
  exit 1
fi

cat <<EOF
OK single-commit export ready.
Next steps:
  cd "$OUTPUT"
  git remote add origin https://github.com/<org>/<repo>.git
  git push -u origin $BRANCH
  git tag v1.0.0 && git push origin v1.0.0
This code-only release has no pretrained checkpoint assets to upload.
The required SMART map vocabulary is downloaded from its pinned upstream URL
by scripts/assets/download_assets.sh.
EOF
