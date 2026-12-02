# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SET_PUBLIC_REPO = ROOT / "scripts/internal/set_public_repo.py"
EXPORT_SNAPSHOT = ROOT / "scripts/internal/export_public_snapshot.sh"


# A synthetic source makes URL/export tests run in both review and public trees.
PERSONAL = "https://github.com/example-lab/private-source"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "assets").mkdir(parents=True)
    (repo / "configs").mkdir()
    (repo / "README.md").write_text(
        "# Demo\n\n```bash\n"
        f"git clone --branch release {PERSONAL}.git\ncd Flow-ERD\n```\n",
        encoding="utf-8",
    )
    (repo / "CITATION.cff").write_text(
        f'license-url: "{PERSONAL}/blob/release/NOTICE"\n'
        f'repository-code: "{PERSONAL}"\n',
        encoding="utf-8",
    )
    (repo / "configs/model.yaml").write_text(
        f'method_link: "{PERSONAL}"\n', encoding="utf-8"
    )
    (repo / "assets/manifest.json").write_text(
        json.dumps(
            {"url": f"{PERSONAL}/releases/download/v1.0.0/a.ckpt", "sha256": "abc"}
        ),
        encoding="utf-8",
    )
    (repo / "unrelated.txt").write_text("no url here\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    return repo


def _run_tool(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SET_PUBLIC_REPO), "--source-url", PERSONAL, *args],
        capture_output=True,
        text=True,
    )


def test_readme_bootstrap_targets_public_repository() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    pipeline = readme.split("## Full Pipeline\n", 1)[1]
    bootstrap = pipeline.split("```bash\n", 1)[1].split("```", 1)[0]
    assert bootstrap.strip().splitlines() == [
        "git clone https://github.com/naver/flow-erd.git",
        "cd flow-erd",
        "./scripts/environment/setup.sh",
        "conda activate flow-erd",
    ]
    setup = (ROOT / "scripts/environment/setup.sh").read_text(encoding="utf-8")
    assert 'CONDA_ENV="${FLOWERD_CONDA_ENV:-flow-erd}"' in setup


def test_setup_entrypoint_works_in_public_named_clone(tmp_path: Path) -> None:
    # Use a local source so layout verification needs neither GitHub access
    # nor package downloads or a new Conda environment.
    _git(tmp_path, "clone", "--quiet", "--no-hardlinks", str(ROOT), "flow-erd")
    clone = tmp_path / "flow-erd"
    assert _git(clone, "rev-parse", "HEAD") == _git(ROOT, "rev-parse", "HEAD")
    subprocess.run(
        ["bash", "-n", "scripts/environment/setup.sh"], cwd=clone, check=True
    )
    result = subprocess.run(
        ["./scripts/environment/setup.sh", "--help"],
        cwd=clone,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Usage: scripts/environment/setup.sh" in result.stdout


def test_check_reports_every_file_naming_the_personal_repository(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    result = _run_tool("--root", str(repo), "--check")
    assert result.returncode == 1
    for name in (
        "README.md",
        "CITATION.cff",
        "configs/model.yaml",
        "assets/manifest.json",
    ):
        assert name in result.stdout
    assert "unrelated.txt" not in result.stdout


def test_rewrite_points_every_reference_at_the_public_repository(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    result = _run_tool("--root", str(repo), "--org", "naver", "--name", "flow-erd")
    assert result.returncode == 0, result.stderr

    readme = (repo / "README.md").read_text(encoding="utf-8")
    assert "git clone --branch main https://github.com/naver/flow-erd.git" in readme
    assert "cd flow-erd" in readme
    citation = (repo / "CITATION.cff").read_text(encoding="utf-8")
    assert "https://github.com/naver/flow-erd/blob/main/NOTICE" in citation
    assert 'repository-code: "https://github.com/naver/flow-erd"' in citation
    manifest = json.loads((repo / "assets/manifest.json").read_text(encoding="utf-8"))
    assert manifest["url"] == (
        "https://github.com/naver/flow-erd/releases/download/v1.0.0/a.ckpt"
    )
    assert manifest["sha256"] == "abc"
    assert PERSONAL not in (repo / "configs/model.yaml").read_text(encoding="utf-8")

    check = _run_tool("--root", str(repo), "--check")
    assert check.returncode == 0, check.stdout


@pytest.mark.parametrize("name", ["Flow-ERD", "flow erd", "-flow", ""])
def test_rewrite_rejects_names_that_are_not_lowercase_slugs(
    tmp_path: Path, name: str
) -> None:
    repo = _make_repo(tmp_path)
    result = _run_tool("--root", str(repo), "--name", name)
    assert result.returncode == 2
    assert PERSONAL in (repo / "CITATION.cff").read_text(encoding="utf-8")


def test_export_script_has_valid_shell_syntax() -> None:
    subprocess.run(["bash", "-n", str(EXPORT_SNAPSHOT)], check=True)


@pytest.fixture
def export_source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    paths = _git(ROOT, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    for name in paths.split("\0"):
        if name and (ROOT / name).is_file():
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
    _git(source, "init", "-q", "-b", "main")
    _git(
        source,
        "-c",
        "user.name=Release Test",
        "-c",
        "user.email=release@example.com",
        "add",
        "-A",
    )
    _git(
        source,
        "-c",
        "user.name=Release Test",
        "-c",
        "user.email=release@example.com",
        "commit",
        "-qm",
        "Synthetic review tree",
    )
    return source


@pytest.mark.parametrize("for_review", [False, True])
def test_export_produces_one_audited_commit(
    tmp_path: Path,
    export_source: Path,
    for_review: bool,
) -> None:
    output = tmp_path / "public"
    result = subprocess.run(
        [
            "bash",
            str(export_source / "scripts/internal/export_public_snapshot.sh"),
            "--output",
            str(output),
            "--author",
            "Flow-ERD Release <release@example.com>",
            *(["--for-review"] if for_review else []),
        ],
        cwd=export_source,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _git(output, "rev-list", "--count", "HEAD").strip() == "1"
    assert _git(output, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
    assert not (output / ".git" / "refs" / "remotes").exists()
    for name in ("docs/RELEASE_REVIEW.md", "docs/PUBLIC_RELEASE_CHECKLIST.md"):
        assert (output / name).exists() == (
            for_review and (export_source / name).exists()
        )
    assert not (output / "docs/NAVER_REVIEW_REQUEST.md").exists()
    manifest = json.loads(
        (output / "licenses/license_manifest.json").read_text(encoding="utf-8")
    )
    listed = {
        path
        for component in manifest["components"].values()
        for path in component["files"]
    }
    assert ("docs/RELEASE_REVIEW.md" in listed) == (
        for_review and (export_source / "docs/RELEASE_REVIEW.md").exists()
    )
    assert "docs/NAVER_REVIEW_REQUEST.md" not in listed
    assert (output / "NOTICE").exists()
    assert (output / "LICENSE").exists()
    assert "OK release_audit" in result.stdout
    assert "OK license_manifest" in result.stdout
    assert (output / "assets/manifest.json").read_bytes() == (
        export_source / "assets/manifest.json"
    ).read_bytes()


@pytest.mark.parametrize(
    "suffix", [".ckpt", ".safetensors", ".tfrecord", ".pkl", ".zip"]
)
def test_export_rejects_model_and_data_payloads(
    tmp_path: Path,
    export_source: Path,
    suffix: str,
) -> None:
    payload = export_source / f"accidental{suffix}"
    payload.write_bytes(b"synthetic payload")
    _git(export_source, "add", "-f", payload.name)
    _git(
        export_source,
        "-c",
        "user.name=Release Test",
        "-c",
        "user.email=release@example.com",
        "commit",
        "-qm",
        "Synthetic accidental payload",
    )
    result = subprocess.run(
        [
            "bash",
            str(export_source / "scripts/internal/export_public_snapshot.sh"),
            "--output",
            str(tmp_path / "rejected"),
            "--author",
            "Release Test <release@example.com>",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "model/data payload in code-only tree" in result.stdout
    assert "OK single-commit export ready" not in result.stdout


def test_rewrite_without_metadata_is_not_reported_as_success(tmp_path: Path) -> None:
    repo = tmp_path / "empty"
    repo.mkdir()
    _git(repo, "init", "-q")
    result = subprocess.run(
        [sys.executable, str(SET_PUBLIC_REPO), "--root", str(repo)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "no source URL found" in result.stderr


def test_code_only_manifest_rejects_model_downloads(tmp_path: Path) -> None:
    from scripts.internal.publication_policy import code_only_findings

    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/manifest.json").write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "name": "afm",
                        "group": "models",
                        "url": "https://example.com/model.ckpt",
                    }
                ]
            }
        )
    )
    assert "non-vocabulary asset" in code_only_findings(tmp_path, [])[0]


def test_export_checks_committed_urls_not_dirty_source(
    tmp_path: Path,
    export_source: Path,
) -> None:
    citation = export_source / "CITATION.cff"
    original = citation.read_text()
    citation.write_text(original.replace("https://github.com/naver/flow-erd", PERSONAL))
    _git(export_source, "add", "CITATION.cff")
    _git(
        export_source,
        "-c",
        "user.name=Release Test",
        "-c",
        "user.email=release@example.com",
        "commit",
        "-qm",
        "Synthetic old committed URL",
    )
    citation.write_text(original)
    result = subprocess.run(
        [
            "bash",
            str(export_source / "scripts/internal/export_public_snapshot.sh"),
            "--output",
            str(tmp_path / "rejected"),
            "--author",
            "Release Test <release@example.com>",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "repository destination mismatch: CITATION.cff" in result.stdout
    assert "OK single-commit export ready" not in result.stdout
