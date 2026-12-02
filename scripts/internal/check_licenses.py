#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Verify the file-scoped license inventory and required source notices."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "licenses" / "license_manifest.json"
CODE_SUFFIXES = {".py", ".sh", ".yaml", ".yml"}
NAVER_CODE_FILES = {
    ".github/workflows/ci.yml",
    "Makefile",
    "configs/callbacks/epoch_last_checkpoint.yaml",
    "configs/model/smart_flow.yaml",
    "install/Dockerfile",
}
# Documentation files that carry the NAVER notice as HTML comments instead
# of the hash-comment header.
HTML_NOTICE_FILES = {
    "docs/DIVERSITY_METRICS.md",
    "docs/assets/hero_9scenes_play_overlay.svg",
}
LEGAL_CODE_FILE = "licenses/CC_BY_NC_SA_4.0_LICENSE"


def tracked_files() -> set[str]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return {item.decode() for item in result.stdout.split(b"\0") if item}


def is_naver_code(path: str) -> bool:
    return Path(path).suffix in CODE_SUFFIXES or path in NAVER_CODE_FILES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--require-confirmed-owner", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    components = manifest.get("components", {})
    errors: list[str] = []
    assignments: dict[str, str] = {}
    owner_config = manifest.get("copyright_owner", {})
    copyright_owner = str(owner_config.get("name") or "").strip()
    owner_status = str(owner_config.get("status") or "").strip()
    owner_evidence = owner_config.get("evidence")
    if not copyright_owner:
        errors.append("copyright_owner: missing name")
    if owner_status not in {"confirmed", "unconfirmed"}:
        errors.append("copyright_owner: status must be confirmed or unconfirmed")
    if args.require_confirmed_owner and (
        owner_status != "confirmed" or not owner_evidence
    ):
        errors.append(
            f'copyright owner "{copyright_owner or "unknown"}" is not confirmed'
        )
    license_line = (
        "CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)"
    )
    # The SPDX line under the NAVER notice lets automated tools read each
    # file's license.
    spdx_id = "SPDX-License-Identifier: CC-BY-NC-SA-4.0"
    naver_header = (
        f"# Flow-ERD\n# Copyright (c) 2026 {copyright_owner}\n# {license_line}\n"
        f"# {spdx_id}\n"
    )
    html_notice = (
        f"<!-- Flow-ERD; Copyright (c) 2026 {copyright_owner}; {license_line} -->\n"
        f"<!-- {spdx_id} -->"
    )

    for name, component in components.items():
        for field in ("owner", "source", "license", "files"):
            if not component.get(field):
                errors.append(f"{name}: missing {field}")
        if name != "flow-erd" and not (
            component.get("source_commit") or component.get("retrieved_date")
        ):
            errors.append(f"{name}: missing source_commit or retrieved_date")
        if component.get("source_commit") and component.get(
            "source_commit"
        ) not in component.get("source", ""):
            errors.append(f"{name}: source does not contain source_commit")
        if component.get("notice_files") and not component.get("modified_by"):
            errors.append(f"{name}: missing modified_by")
        if component.get("license") == "NOASSERTION" and not component.get(
            "review_required"
        ):
            errors.append(f"{name}: NOASSERTION requires review_required=true")
        if name == "flow-erd" and component.get("owner") != copyright_owner:
            errors.append(f"{name}: owner must match copyright_owner.name")
        if (
            component.get("modified_by")
            and component.get("modified_by") != copyright_owner
        ):
            errors.append(f"{name}: modified_by must match copyright_owner.name")
        license_file = component.get("license_file")
        if license_file and not (ROOT / license_file).is_file():
            errors.append(f"{name}: missing license file {license_file}")
        for path in component.get("files", []):
            if path in assignments:
                errors.append(
                    f"{path}: assigned to both {assignments[path]} and {name}"
                )
            assignments[path] = name

    tracked = tracked_files()
    for path in sorted(tracked - assignments.keys()):
        errors.append(f"{path}: unassigned")
    for path in sorted(assignments.keys() - tracked):
        errors.append(f"{path}: listed but not tracked")

    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    if f"Copyright (c) 2026 {copyright_owner}" not in notice:
        errors.append("NOTICE: copyright owner does not match manifest")
    for name, component in components.items():
        if name == "flow-erd":
            continue
        license_file = component.get("license_file")
        for path in component.get("files", []):
            if path != license_file and f"  {path}\n" not in notice:
                errors.append(f"{path}: missing from NOTICE")

    # LICENSE is the CC BY-NC-SA 4.0 legal code with a short project notice
    # above it. Accept that form: the legal code itself
    # must be unmodified (it is kept verbatim in LEGAL_CODE_FILE), and anything
    # before it must be a short copyright notice.
    license_text = (ROOT / "LICENSE").read_bytes()
    legal_code_path = ROOT / LEGAL_CODE_FILE
    if not legal_code_path.is_file():
        errors.append(f"{LEGAL_CODE_FILE}: CC BY-NC-SA 4.0 legal code file missing")
    else:
        legal_code = legal_code_path.read_bytes()
        if license_text != legal_code:
            prefix, sep, rest = license_text.partition(legal_code)
            if not sep or rest or len(prefix) > 500 or b"Copyright" not in prefix:
                errors.append(
                    "LICENSE must be the unmodified CC BY-NC-SA 4.0 legal code, "
                    "optionally preceded by a short copyright notice"
                )

    waymo = components.get("waymo-wosac-config", {})
    for path in waymo.get("notice_files", []):
        text = (ROOT / path).read_text(encoding="utf-8")
        if (
            f"# Source: {waymo.get('source')}" not in text
            or f"# Modified by {copyright_owner}" not in text
        ):
            errors.append(f"{path}: Waymo provenance missing")
    for path in waymo.get("files", []):
        if Path(path).suffix != ".textproto":
            continue
        text = (ROOT / path).read_text(encoding="utf-8")
        if (
            f"# Source: {waymo.get('source')}" not in text
            or f"# Modified by {copyright_owner}" not in text
        ):
            errors.append(f"{path}: Waymo textproto provenance missing")

    for name in ("smart",):
        component = components.get(name, {})
        for path in component.get("notice_files", []):
            text = (ROOT / path).read_text(encoding="utf-8")
            if (
                component.get("source") not in text
                or f"Modified by {copyright_owner}" not in text
            ):
                errors.append(f"{path}: {name} provenance missing")

    # Files derived from CAT-K carry the NVIDIA Source Code License for CAT-K
    # instead of CC BY-NC-SA 4.0, with the research-or-evaluation limitation.
    catk = components.get("nvidia-cat-k", {})
    catk_header = (
        f"# Flow-ERD\n# Copyright (c) 2026 {copyright_owner}\n"
        "# Derived from CAT-K (https://github.com/NVlabs/catk),\n"
    )
    catk_terms = (
        "# NVIDIA Source Code License for CAT-K (licenses/NVIDIA_CATK_LICENSE):\n"
        "# research or evaluation purposes only.\n"
    )
    # Section 3.1(c): the notice CAT-K's files carry, kept without modification.
    catk_original_notice = "# Original CAT-K notice:\n" + (
        "# Not a contribution\n"
        "# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as\n"
        "# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:\n"
        "# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        "# SPDX-License-Identifier: LicenseRef-NvidiaProprietary\n"
        "#\n"
        "# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual\n"
        "# property and proprietary rights in and to this material, related\n"
        "# documentation and any modifications thereto. Any use, reproduction,\n"
        "# disclosure or distribution of this material and related documentation\n"
        "# without an express license agreement from NVIDIA CORPORATION or\n"
        "# its affiliates is strictly prohibited.\n"
    )
    if catk:
        if "research or evaluation purposes only" not in notice:
            errors.append("NOTICE: CAT-K use limitation missing")
        original = set(catk.get("original_notice_files", []))
        for path in sorted(original - set(catk.get("notice_files", []))):
            errors.append(f"{path}: original_notice_files must be notice_files")
        for path in catk.get("notice_files", []):
            if assignments.get(path) != "nvidia-cat-k":
                errors.append(f"{path}: CAT-K-derived file must be in nvidia-cat-k")
            text = (ROOT / path).read_text(encoding="utf-8")
            # Hydra package directives must stay on line one.
            offset = text.find("\n") + 1 if text.startswith("# @package ") else 0
            head = "\n".join(text[offset:].split("\n")[:8]) + "\n"
            if not text.startswith(catk_header, offset) or catk_terms not in head:
                errors.append(f"{path}: NVIDIA CAT-K header missing")
            if path in original and catk_original_notice not in text[:2000]:
                errors.append(f"{path}: original CAT-K notice missing or modified")
            if license_line in text:
                errors.append(
                    f"{path}: CAT-K-derived file must not carry CC BY-NC-SA 4.0"
                )

    # Files adapted from lightning-hydra-template are NAVER-authored, stay in
    # flow-erd and carry the MIT attribution directly under the NAVER header.
    template = components.get("lightning-hydra-template", {})
    template_notice = naver_header + (
        "#\n"
        "# Adapted from lightning-hydra-template\n"
        "# (https://github.com/ashleve/lightning-hydra-template),\n"
        "# Copyright (c) 2021 ashleve, MIT License "
        "(licenses/LIGHTNING_HYDRA_TEMPLATE_LICENSE).\n"
    )
    for path in template.get("notice_files", []):
        if assignments.get(path) != "flow-erd":
            errors.append(f"{path}: adapted template file must be in flow-erd")
        text = (ROOT / path).read_text(encoding="utf-8")
        if not text.startswith(template_notice):
            errors.append(f"{path}: lightning-hydra-template attribution missing")
        if f"  {path}\n" not in notice:
            errors.append(f"{path}: missing from NOTICE")

    for path in components.get("flow-erd", {}).get("files", []):
        if not is_naver_code(path):
            continue
        text = (ROOT / path).read_text(encoding="utf-8")
        header_offset = 0
        # Shebang lines and Hydra package directives must stay on line one.
        if text.startswith(("#!", "# @package ")):
            header_offset = text.find("\n") + 1
        if not text.startswith(naver_header, header_offset):
            errors.append(f"{path}: NAVER CC BY-NC-SA 4.0 header missing")
    for path in sorted(HTML_NOTICE_FILES):
        if path not in components.get("flow-erd", {}).get("files", []):
            errors.append(f"{path}: HTML notice file not in flow-erd component")
            continue
        head = "\n".join((ROOT / path).read_text(encoding="utf-8").split("\n")[:4])
        if html_notice not in head:
            errors.append(f"{path}: NAVER CC BY-NC-SA 4.0 HTML notice missing")

    if errors:
        print("License check failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    if owner_status != "confirmed":
        print(
            f'WARNING: copyright owner "{copyright_owner}" is unconfirmed; '
            "see the release review record"
        )
    print(
        f"OK license_manifest files={len(tracked)} components={len(components)} "
        f"owner_status={owner_status}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
