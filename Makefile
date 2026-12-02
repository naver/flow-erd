# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

.PHONY: setup assets data doctor pretrain finetune evaluate wosac demo test audit audit-checkpoints license ci review-copy public-check public-snapshot

PYTHON ?= python

setup:
	./scripts/environment/setup.sh --dev

assets:
	./scripts/assets/download_assets.sh

data:
	@test -n "$(WOMD_INPUT_ROOT)" || (echo "Set WOMD_INPUT_ROOT." >&2; exit 1)
	./scripts/data/prepare_data.sh --input-root "$(WOMD_INPUT_ROOT)" --output-root "$${FLOWERD_CACHE_ROOT:-$(CURDIR)/data/smart_cache}"

doctor:
	./scripts/environment/doctor.sh --workflow setup --strict-dependencies

pretrain:
	./scripts/training/pretrain_afm.sh

finetune:
	./scripts/training/finetune_erd.sh

evaluate:
	./scripts/evaluation/evaluate.sh

wosac:
	./scripts/evaluation/build_wosac_archive.sh

demo:
	$(PYTHON) scripts/examples/demo.py

test:
	$(PYTHON) -m pytest -q tests/public_release

audit:
	$(PYTHON) scripts/internal/audit_release.py --strict --code-only

CHECKPOINTS ?= $(wildcard checkpoints/*.ckpt)
audit-checkpoints:
	@test -n "$(CHECKPOINTS)" || (echo "No checkpoints found." >&2; exit 1)
	$(PYTHON) scripts/internal/audit_checkpoints.py scan $(CHECKPOINTS)

license:
	$(PYTHON) scripts/internal/check_licenses.py

public-check:
	$(PYTHON) scripts/internal/set_public_repo.py --check

SNAPSHOT_DIR ?= ../flow-erd-public
AUTHOR ?=
# Extra flags for the export, e.g. EXPORT_ARGS=--run-ci, which the release
# checklist asks for on the final export.
EXPORT_ARGS ?=
public-snapshot:
	@test -n "$(AUTHOR)" || (echo 'Set AUTHOR="Name <company address>" for the public commit.' >&2; exit 1)
	bash scripts/internal/export_public_snapshot.sh --output "$(SNAPSHOT_DIR)" --author "$(AUTHOR)" $(EXPORT_ARGS)

# A review copy built before the public repository exists. It differs from the
# public export in two ways: the repository URLs may still name the development
# repository, and the review documents stay in.
REVIEW_DIR ?= ../flow-erd-review-copy
review-copy:
	@test -n "$(AUTHOR)" || (echo 'Set AUTHOR="Name <company address>" for the review commit.' >&2; exit 1)
	bash scripts/internal/export_public_snapshot.sh --output "$(REVIEW_DIR)" --author "$(AUTHOR)" --allow-personal-url --for-review $(EXPORT_ARGS)

ci: test audit license
	cffconvert --validate
	ruff check scripts tests/public_release
	ruff format --check scripts tests/public_release
	$(PYTHON) -m compileall -q scripts src
