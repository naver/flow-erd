# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from scripts.internal.doctor import _version_matches


REQUIRED_EXECUTABLES = (
    "scripts/environment/setup.sh",
    "scripts/data/download_womd.sh",
    "scripts/assets/download_assets.sh",
    "scripts/data/prepare_data.sh",
    "scripts/training/pretrain_afm.sh",
    "scripts/training/finetune_erd.sh",
    "scripts/evaluation/evaluate.sh",
    "scripts/evaluation/build_wosac_archive.sh",
)

REMOVED_RUNTIME_OPTIONS = (
    "flow_solver_method",
    "flow_solver_steps",
    "sample_method",
    "closed_loop_rollout_mode",
    "unfrozen_range",
    "use_lqr",
    "lqr_commit",
    "use_stop_motion",
    "validation_open_seed",
    "validation_closed_seed",
    "torch_strict_algorithms",
    "distribution_matching_objective",
    "clean_dmd_normalizer_eps",
    "random_terminal_step",
    "agent_token_file",
    "train_use_eval_agent_selection",
    "train_max_num",
    "train_memory_balanced_batches",
    "train_memory_balance_metadata_cache",
    "train_memory_balance_metadata_num_workers",
    "train_memory_balance_build_on_missing",
    "train_memory_balance_agent_weight",
    "train_memory_balance_current_valid_agent_weight",
    "train_memory_balance_valid_agent_step_weight",
    "train_memory_balance_map_weight",
    "train_memory_balance_seed",
    "stateless_noise",
    "wosac_cpd_reference",
    "skip_empty_open_loop_optimizer_guard",
    "train_open_loop_metrics",
    "flow_target_sidecar_dir",
    "flow_target_sidecar_read",
    "flow_target_sidecar_write",
    "flow_target_sidecar_required",
    "train_flow_target_sidecar_root",
    "train_flow_target_sidecar_required",
    "sidecar-max-samples",
    "sidecar-devices",
    "project_dmd_to_pose_space",
    "train_full_flow_decoder_only",
    "clean_dmd_per_channel_normalizer",
    "detach_block_transition",
    "dmd_use_teacher_alignment_filter",
    "dmd_use_trust_region_filter",
    "dmd_use_injection_ramp",
    "eval_sampling_noise",
    "n_batch_sim_agents_metric",
    "strict_scorer_scene_num",
    "sim_agents_metric_workers",
    "delete_local_videos_after_wandb_upload",
    "cleanup_local_video",
    "drain_completed_futures",
    "sim_agents_context_cache_size",
    "estimator_updates_per_step",
    "lr_total_steps",
    "val_closed_loop",
    "estimator_warmup_epochs",
    "train_epoch_sample_fraction_shuffle_flag",
    "shuffle_fraction_each_epoch",
    "generated_estimator_skip_warmup_on_load",
    "generated_estimator_bank_snapshot_path",
    "generated_estimator_bank_target_warmup_epochs",
    "generated_estimator_bank_loaded_warmup_epochs",
    "generated_estimator_bank_upload_artifact",
    "generated_estimator_bank_upload_on_warmup_end",
    "detach_train_metric_clean",
    "self_forced_start_epoch",
    "set_model_for_finetuning",
    "flow_solver_eps",
    "normalize_direction",
    "entropy_beta_anneal_to",
    "optimizer_beta1",
    "optimizer_beta2",
    "weight_decay",
    "dmd_use_stable_scale_filter",
    "use_distribution_matching_loss",
    "dmd_stable_scale_scope",
    "stable_scale_group_index",
    "start_anchor_stride",
    "cycle_start_anchor_per_epoch",
    "path_flow_velocity_for_anchors",
    "self_forced_multi_anchor",
    "cache_frozen_map_features",
    "validation_rollout_sampling",
    "clean_dmd_tau_low",
    "clean_dmd_tau_high",
    "generated_estimator_init_strict",
    "vis_flow_preview",
)

REMOVED_CONFIG_OPTIONS = (
    "control_pos_scale_m",
    "control_pedestrian_yaw_scale_rad",
    "control_cyclist_yaw_scale_rad",
    "flow_solver_steps",
    "control_vehicle_yaw_scale_rad",
    "num_sanity_val_steps",
    "gradient_as_bucket_view",
    "use_distributed_sampler",
    "sync_batchnorm",
    "limit_train_batches",
    "limit_test_batches",
    "train_epoch_sample_fraction_shuffle_flag",
    "detach_train_metric_clean",
    "start_epoch",
    "finetune:",
    "flow_solver_eps",
    "normalize_direction",
    "entropy_beta_anneal_to",
    "optimizer_beta1",
    "optimizer_beta2",
    "weight_decay",
    "dmd_use_stable_scale_filter",
    "use_distribution_matching_loss",
    "dmd_stable_scale_scope",
    "start_anchor_stride",
    "cycle_start_anchor_per_epoch",
    "cache_frozen_map_features",
    "validation_rollout_sampling",
    "clean_dmd_tau_low",
    "clean_dmd_tau_high",
    "generated_estimator_init_strict",
    "vis_flow_preview",
)

REMOVED_DATA_PATH_CONFIGS = (
    "train_raw_dir",
    "val_raw_dir",
    "test_raw_dir",
    "val_tfrecords_splitted",
)

REMOVED_LAUNCHERS = (
    "scripts/train.sh",
    "scripts/train_flow.sh",
    "scripts/local_val.sh",
    "scripts/local_val_flow.sh",
    "scripts/sim_agents_sub_flow.sh",
    "scripts/wosac_sub.sh",
    "scripts/run_ccdmd_reference.sh",
    "scripts/run_ccdmd_nozone_betasweep.sh",
)

REMOVED_HARDWARE_PRESETS = (
    "configs/experiment/finetune_flow_prefix_valid_a100_4x2.yaml",
    "configs/experiment/finetune_flow_prefix_valid_a100_4x2_fw30.yaml",
    "configs/experiment/finetune_flow_prefix_valid_h100_4.yaml",
    "configs/experiment/pre_bc_flow_2x4_h100.yaml",
    "configs/experiment/pre_bc_flow_4_h100.yaml",
    "configs/experiment/pre_bc_flow_6_h100.yaml",
    "configs/experiment/pre_bc_flow_control_2x4_h100.yaml",
    "configs/experiment/pre_bc_flow_control_4_h100.yaml",
    "configs/experiment/pre_bc_flow_control_8_h100.yaml",
    "configs/experiment/self_forced_npfm_a100x4x2.yaml",
    "configs/experiment/self_forced_npfm_h100_4.yaml",
    "configs/experiment/self_forced_npfm_h100_6.yaml",
    "configs/experiment/self_forced_npfm_h100_8.yaml",
)


def test_documented_entry_points_exist_and_are_executable() -> None:
    for name in REQUIRED_EXECUTABLES:
        path = Path(name)
        assert path.is_file(), name
        assert os.access(path, os.X_OK), name


def test_paper_citation_metadata_and_author_supplied_bibtex_agree() -> None:
    root = Path(__file__).resolve().parents[2]
    bibtex = (root / "CITATION.bib").read_text(encoding="utf-8").strip()
    readme = (root / "README.md").read_text(encoding="utf-8")
    displayed = readme.split("```bibtex\n", 1)[1].split("```", 1)[0].strip()
    assert displayed == bibtex
    assert bibtex.startswith("@misc{hwangom2026flowerd,")
    assert "eprint        = {2607.06957}" in bibtex
    assert "doi           = {10.48550/arXiv.2607.06957}" in bibtex
    citation = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))
    paper = citation["preferred-citation"]
    assert paper["type"] == "generic"
    assert paper["title"] == (
        "Flow-ERD: Agent-type Aware Flow Matching with Entropy-Regularized "
        "Distillation for Diverse Traffic Simulation"
    )
    assert paper["year"] == 2026
    assert paper["doi"] == "10.48550/arXiv.2607.06957"
    assert paper["url"] == "https://arxiv.org/abs/2607.06957"
    expected_authors = [
        ("Hwang", "Seulbin"),
        ("Om", "Kiyoung"),
        ("Kim", "Daejung"),
        ("Lee", "Jinhan"),
    ]
    for entry in (citation, paper):
        assert [
            (author["family-names"], author["given-names"])
            for author in entry["authors"]
        ] == expected_authors


def test_scripts_are_grouped_by_purpose() -> None:
    scripts_root = Path("scripts")
    assert not list(scripts_root.glob("*.sh"))
    assert not list(scripts_root.glob("*.py"))
    for directory in (
        "assets",
        "benchmarks",
        "data",
        "environment",
        "evaluation",
        "examples",
        "internal",
        "training",
    ):
        assert (scripts_root / directory).is_dir(), directory


def test_source_packages_are_grouped_by_responsibility() -> None:
    packages = {
        "callbacks",
        "common",
        "config",
        "controls",
        "data",
        "entrypoints",
        "layers",
        "logging",
        "metrics",
        "models",
        "road",
        "tokens",
        "waymo",
    }
    tracked_source_files = subprocess.run(
        ["git", "ls-files", "src"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert tracked_source_files
    for name in tracked_source_files:
        parts = Path(name).parts
        assert len(parts) == 3, f"source path exceeds one package depth: {name}"
        assert parts[1] in packages, name

    assert not list(Path("src").glob("*.py"))
    assert not Path("src/flow_erd").exists()
    assert not Path("src/utils").exists()
    for package in packages:
        assert (Path("src") / package / "__init__.py").is_file(), package

    model_config = Path("configs/model/smart_flow.yaml").read_text(encoding="utf-8")
    assert "_target_: src.models.smart_flow.SMARTFlow" in model_config

    runtime_files = [
        *Path("configs").rglob("*.yaml"),
        *Path("scripts").rglob("*.py"),
        *Path("src").rglob("*.py"),
        *Path("tools").rglob("*.py"),
    ]
    for path in runtime_files:
        text = path.read_text(encoding="utf-8")
        assert "src.flow_erd" not in text, path
        assert "src.utils" not in text, path


def test_hydra_package_directives_remain_first() -> None:
    for path in Path("configs").rglob("*.yaml"):
        lines = path.read_text(encoding="utf-8").splitlines()
        if "# @package _global_" in lines:
            assert lines[0] == "# @package _global_", path


def test_womd_download_has_one_public_command() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    script = Path("scripts/data/download_womd.sh").read_text(encoding="utf-8")

    assert "./scripts/data/download_womd.sh" in readme
    assert "gcloud storage rsync" not in readme
    assert "waymo_open_dataset_motion_v_1_3_0/uncompressed/scenario" in script
    assert "for split in training validation testing" in script
    assert 'WOMD_ROOT="$REPO_ROOT/data/womd_scenarios"' in script


def test_noncanonical_launchers_and_hardware_presets_are_absent() -> None:
    for name in (*REMOVED_LAUNCHERS, *REMOVED_HARDWARE_PRESETS):
        assert not Path(name).exists(), name


def test_release_audit_passes() -> None:
    subprocess.run(
        [sys.executable, "scripts/internal/audit_release.py", "--strict"],
        check=True,
    )


def test_readme_links_to_core_release_documents() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "actions/workflows" not in readme
    for target in (
        "docs/DATASET.md",
        "docs/REPRODUCIBILITY.md",
        "scripts/README.md",
        "NOTICE",
        "CITATION.cff",
    ):
        assert target in readme
        assert Path(target).is_file()


def test_flow_erd_and_third_party_licenses_are_separated() -> None:
    license_text = Path("LICENSE").read_text(encoding="utf-8")
    notices = Path("NOTICE").read_text(encoding="utf-8")
    manifest = json.loads(
        Path("licenses/license_manifest.json").read_text(encoding="utf-8")
    )

    # LICENSE is the unmodified CC BY-NC-SA 4.0 legal code preceded by a short
    # project notice, the form scripts/internal/check_licenses.py
    # permits. The legal code itself is kept verbatim under licenses/ and is
    # pinned to the official creativecommons.org text by hash.
    legal_code_path = Path("licenses/CC_BY_NC_SA_4.0_LICENSE")
    assert hashlib.sha256(legal_code_path.read_bytes()).hexdigest() == (
        "e66c269d4819aaab34b49ef5220c4ddab6756f21bb5180761a4eb8561f2b7bbd"
    )
    legal_code = legal_code_path.read_text(encoding="utf-8")
    assert "Attribution-NonCommercial-ShareAlike 4.0 International" in legal_code
    prefix, separator, rest = license_text.partition(legal_code)
    assert separator, "LICENSE must contain the CC BY-NC-SA 4.0 legal code"
    assert not rest, "nothing may follow the legal code"
    assert "Copyright (c) 2026 NAVER LABS Corp." in prefix
    assert len(prefix) < 500, "only a short project notice may precede it"
    assert "Apache License" not in license_text
    assert "NVIDIA Source Code License for CAT-K" not in license_text
    # Files derived from CAT-K are under the NVIDIA Source Code License for
    # CAT-K (research or evaluation only), never under CC BY-NC-SA 4.0.
    catk = manifest["components"]["nvidia-cat-k"]
    assert catk["license_file"] == "licenses/NVIDIA_CATK_LICENSE"
    assert catk["source"].startswith("https://github.com/NVlabs/catk/tree/")
    assert (
        Path(catk["license_file"])
        .read_text(encoding="utf-8")
        .startswith("NVIDIA Source Code License for CAT-K")
    )
    assert len(catk["notice_files"]) == 19
    assert "research or evaluation purposes only" in notices
    for catk_path in catk["notice_files"]:
        assert catk_path in catk["files"]
        assert catk_path not in manifest["components"]["flow-erd"]["files"]
        assert f"  {catk_path}\n" in notices
        head = "\n".join(Path(catk_path).read_text(encoding="utf-8").splitlines()[:8])
        assert "NVIDIA Source Code License for CAT-K" in head
        assert "research or evaluation purposes only" in head
        assert "CC BY-NC-SA" not in head
    assert len(catk["original_notice_files"]) == 16
    for catk_path in catk["original_notice_files"]:
        text = Path(catk_path).read_text(encoding="utf-8")
        assert "# Original CAT-K notice:\n# Not a contribution\n" in text
        assert "# its affiliates is strictly prohibited.\n" in text
    # The SMART-derived files cite the SMART original, never the CAT-K fork,
    # so readers do not take them for NVIDIA-licensed code.
    smart = manifest["components"]["smart"]
    assert smart["source"].startswith("https://github.com/rainmaker22/SMART/tree/")
    for smart_path in smart["notice_files"]:
        head = Path(smart_path).read_text(encoding="utf-8").splitlines()[:4]
        assert head[0] == f"# Source: {smart['source']}"
        assert "NVlabs/catk" not in "\n".join(head)
        assert "# Modified by NAVER LABS Corp." in head
        assert "# SPDX-License-Identifier: Apache-2.0" in head
    assert manifest["components"]["flow-erd"]["license"] == "CC-BY-NC-SA-4.0"
    for naver_path in (
        "configs/data/waymo.yaml",
        "configs/experiment/erd_finetune.yaml",
        "configs/experiment/local_val_flow.yaml",
        "configs/experiment/pre_bc_flow.yaml",
        "configs/experiment/self_forced_npfm.yaml",
        "configs/experiment/sim_agents_sub_flow.yaml",
        "configs/model/smart_flow.yaml",
        "configs/trainer/default.yaml",
        "src/common/geometry.py",
        "src/data/dataset.py",
        "src/metrics/min_ade.py",
        "src/waymo/submission.py",
        "tests/test_metric_submission_contracts.py",
        "tests/test_submission_visual_contract.py",
    ):
        assert naver_path in manifest["components"]["flow-erd"]["files"]


def test_media_and_logo_notices_are_complete() -> None:
    # The shipped demo image and the external Waymo logo carry notices. The
    # demo image is made from WOMD scenes, so it carries the Section 1
    # attribution of the Waymo Dataset License.
    readme = Path("README.md").read_text(encoding="utf-8")
    notice = Path("NOTICE").read_text(encoding="utf-8")
    assets = sorted(
        p.as_posix()
        for p in Path("docs/assets").iterdir()
        if not p.name.startswith(".")
    )
    assert assets == [
        "docs/assets/hero_9scenes_0p5s_play.png",
        "docs/assets/hero_9scenes_play_overlay.svg",
    ]
    for path in assets:
        assert path in readme
        assert f"  {path}\n" in notice
    attribution = "This image was made using the Waymo Open Dataset, provided by Waymo"
    assert attribution in " ".join(readme.split())
    assert attribution in " ".join(notice.split())
    assert readme.count("https://waymo.com/favicon.png") == 2
    for text in (readme, notice):
        flat = " ".join(text.split())
        assert "Waymo logo shown in" in flat
        assert "is a trademark of Waymo LLC" in flat
        assert "not affiliated with, sponsored by, or endorsed by Waymo LLC" in flat


def test_lightning_hydra_template_attribution_is_complete() -> None:
    manifest = json.loads(
        Path("licenses/license_manifest.json").read_text(encoding="utf-8")
    )
    component = manifest["components"]["lightning-hydra-template"]
    assert component["license"] == "MIT"
    terms = Path(component["license_file"]).read_text(encoding="utf-8")
    assert terms.startswith("MIT License\n\nCopyright (c) 2021 ashleve\n")
    assert "Permission is hereby granted, free of charge" in terms
    notices = Path("NOTICE").read_text(encoding="utf-8")
    assert "Copyright (c) 2021 ashleve" in notices
    assert component["license_file"] in notices
    assert set(component["notice_files"]) == {
        "configs/hydra/default.yaml",
        "src/config/instantiation.py",
        "src/logging/config_tree.py",
        "src/logging/hyperparameters.py",
        "src/logging/ranked.py",
    }
    for path in component["notice_files"]:
        # Adapted files stay NAVER-authored: the NAVER header comes first and
        # the MIT attribution follows it directly.
        assert path in manifest["components"]["flow-erd"]["files"]
        head = Path(path).read_text(encoding="utf-8").split("\n")[:8]
        assert head[0] == "# Flow-ERD"
        assert head[3] == "# SPDX-License-Identifier: CC-BY-NC-SA-4.0"
        assert head[5] == "# Adapted from lightning-hydra-template"
        assert "Copyright (c) 2021 ashleve, MIT License" in head[7]
        assert f"  {path}\n" in notices


def test_smart_flow_model_configuration_contract_is_stable() -> None:
    config = yaml.safe_load(
        Path("configs/model/smart_flow.yaml").read_text(encoding="utf-8")
    )
    # The submission method link names the repository, and publication rewrites
    # it (scripts/internal/set_public_repo.py). It is not part of the model
    # contract, so it is held separately instead of being hashed with it: a
    # pinned hash over the URL would turn the documented publication step into a
    # test failure.
    submission = config["model_config"]["sim_agents_submission"]
    assert submission.pop("method_link", None) is not None, (
        "sim_agents_submission.method_link is required; publication rewrites it"
    )
    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert hashlib.sha256(canonical).hexdigest() == (
        "d77e6059127b8ef72ee6b9424145697927260a45a125f1b42298dd917e1b2944"
    )


def test_license_manifest_rejects_unassigned_files(tmp_path: Path) -> None:
    manifest = json.loads(
        Path("licenses/license_manifest.json").read_text(encoding="utf-8")
    )
    manifest["components"]["flow-erd"]["files"].remove("README.md")
    incomplete = tmp_path / "incomplete-license-manifest.json"
    incomplete.write_text(json.dumps(manifest), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/internal/check_licenses.py",
            "--manifest",
            incomplete,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "README.md: unassigned" in result.stdout


def test_copyright_owner_gate_follows_manifest_status() -> None:
    # Before publication the manifest says "unconfirmed" and the gate must
    # fail; once the owner is confirmed and the
    # manifest is updated, the same gate must pass. The test follows the
    # manifest so that confirming the owner does not break CI.
    manifest = json.loads(
        Path("licenses/license_manifest.json").read_text(encoding="utf-8")
    )
    owner = manifest["copyright_owner"]
    result = subprocess.run(
        [
            sys.executable,
            "scripts/internal/check_licenses.py",
            "--require-confirmed-owner",
        ],
        capture_output=True,
        text=True,
    )
    if owner["status"] == "confirmed":
        assert owner.get("evidence"), "confirmed owner needs recorded evidence"
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode == 1
        assert f'copyright owner "{owner["name"]}" is not confirmed' in result.stdout


def test_wosac_submitter_identity_is_not_hardcoded() -> None:
    for path in (
        Path("configs/model/smart_flow.yaml"),
        Path("configs/experiment/sim_agents_sub_flow.yaml"),
    ):
        config = path.read_text(encoding="utf-8")
        assert "authors: []" in config
        assert 'affiliation: ""' in config
        assert 'account_name: ""' in config
        assert "Seulbin Hwang" not in config
        assert "Kiyoung Om" not in config
        assert 'affiliation: "NAVER LABS Corp."' not in config

    citation = Path("CITATION.cff").read_text(encoding="utf-8")
    assert 'affiliation: "NAVER LABS Corp."' in citation


def test_dependency_versions_accept_cuda_wheel_build_suffixes() -> None:
    assert _version_matches("2.1.2+pt24cu121", "2.1.2")
    assert not _version_matches("2.1.1+pt24cu121", "2.1.2")


def test_relative_markdown_links_resolve() -> None:
    markdown_files = [Path("README.md"), *Path("docs").rglob("*.md")]
    link_pattern = re.compile(r"\[[^]]*\]\(([^)]+)\)")
    for document in markdown_files:
        text = document.read_text(encoding="utf-8")
        for target in link_pattern.findall(text):
            path_text = target.split("#", maxsplit=1)[0]
            if not path_text or "://" in path_text or path_text.startswith("mailto:"):
                continue
            resolved = (document.parent / path_text).resolve()
            assert resolved.exists(), f"broken link in {document}: {target}"


def test_removed_runtime_options_do_not_reappear() -> None:
    runtime_files = [
        *Path("configs").rglob("*.yaml"),
        *Path("scripts").rglob("*.py"),
        *Path("src").rglob("*.py"),
    ]
    for path in runtime_files:
        text = path.read_text(encoding="utf-8")
        for option in REMOVED_RUNTIME_OPTIONS:
            assert option not in text, f"removed option {option!r} found in {path}"


def test_continuous_agent_features_are_not_described_as_tokens() -> None:
    runtime_files = [*Path("scripts").rglob("*.py"), *Path("src").rglob("*.py")]
    for path in runtime_files:
        text = path.read_text(encoding="utf-8")
        assert "tokenized_agent" not in text, path
        assert "tokenize_agent" not in text, path


def test_removed_config_options_do_not_reappear() -> None:
    for path in Path("configs").rglob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        for option in REMOVED_CONFIG_OPTIONS:
            assert option not in text, f"removed option {option!r} found in {path}"


def test_canonical_validation_seed_is_four() -> None:
    config = Path("configs/model/smart_flow.yaml").read_text(encoding="utf-8")
    assert re.search(r"^  validation_seed: 4$", config, flags=re.MULTILINE)


def test_evaluation_video_has_one_canonical_output() -> None:
    config = Path("configs/model/smart_flow.yaml").read_text(encoding="utf-8")
    model = Path("src/models/smart_flow.py").read_text(encoding="utf-8")
    renderer = Path("src/waymo/ego3d_visualization.py").read_text(encoding="utf-8")
    canvas = Path("src/waymo/visualization.py").read_text(encoding="utf-8")

    assert "vis_ghost_gt: false" in config
    assert "vis_flow_preview" not in config
    assert "render_evaluation_video" in model
    assert "return_flow_2s_preview = batch_idx < self.n_vis_batch" in model
    assert 'f"rollout_{i_rollout:02d}.mp4"' in renderer
    assert '"gt.mp4"' not in renderer
    assert '"gt.mp4"' not in canvas
    for fixed_setting in (
        "realistic_colors=True",
        "night_mode=False",
        "classic_road=False",
        "side_by_side=False",
        "draw_flow_preview=True",
        "draw_ego_flow_preview=True",
        "draw_flow_preview_bev=True",
    ):
        assert fixed_setting in renderer


def test_self_forced_training_starts_immediately_with_unit_loss_scale() -> None:
    source = Path("src/models/smart_flow.py").read_text(encoding="utf-8")
    assert not re.search(r"\bself_forced_weight\b", source)
    for path in (
        Path("configs/model/smart_flow.yaml"),
        Path("configs/experiment/self_forced_npfm.yaml"),
    ):
        config = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s+weight:\s*", config, flags=re.MULTILINE)


def test_fixed_flow_and_erd_controls_are_internal() -> None:
    flow_source = Path("src/models/flow_local_decoder.py").read_text(encoding="utf-8")
    model_source = Path("src/models/smart_flow.py").read_text(encoding="utf-8")
    assert "self.eps = 1.0e-3" in flow_source
    assert "self_forced_betas = (0.0, 0.999)" in model_source
    assert "tau_low=0.02" in model_source
    assert "tau_high=0.98" in model_source
    assert re.search(
        r"self\.self_forced_generated_estimator\.load_state_dict\(\s*"
        r"state_dict,\s*strict=True,\s*\)",
        model_source,
    )


def test_self_forced_auxiliaries_start_from_the_loaded_generator() -> None:
    model_source = Path("src/models/smart_flow.py").read_text(encoding="utf-8")
    assert (
        "self.self_forced_target_teacher.load_state_dict(encoder_state)" in model_source
    )
    assert (
        "self.self_forced_generated_estimator.load_state_dict(encoder_state)"
        in model_source
    )
    assert "if not self.self_forced_generated_estimator_init_path:" in model_source


def test_rollout_noise_has_one_shared_config_source() -> None:
    model_config = Path("configs/model/smart_flow.yaml").read_text(encoding="utf-8")
    assert re.search(
        r"^  rollout_sampling:\n    noise_scale: 1\.0$",
        model_config,
        flags=re.MULTILINE,
    )
    assert not re.search(
        r"^    sampling:\n      noise_scale:",
        model_config,
        flags=re.MULTILINE,
    )
    self_forced_config = Path("configs/experiment/self_forced_npfm.yaml").read_text(
        encoding="utf-8"
    )
    assert not re.search(r"^\s+noise_scale:", self_forced_config, re.MULTILINE)
    for path in (
        Path("configs/experiment/local_val_flow.yaml"),
        Path("configs/experiment/sim_agents_sub_flow.yaml"),
    ):
        config = path.read_text(encoding="utf-8")
        assert re.search(
            r"^    rollout_sampling:\n      noise_scale: 1\.0$",
            config,
            flags=re.MULTILINE,
        ), path


def test_dataset_paths_come_only_from_cache_root() -> None:
    data_config = Path("configs/data/waymo.yaml").read_text(encoding="utf-8")
    for option in REMOVED_DATA_PATH_CONFIGS:
        assert not re.search(rf"^\s*{option}:", data_config, re.MULTILINE)

    source = Path("src/data/datamodule.py").read_text(encoding="utf-8")
    for split in (
        'cache_root_path / "training"',
        'cache_root_path / "validation"',
        'cache_root_path / "testing"',
        'cache_root_path / "validation_tfrecords_splitted"',
    ):
        assert split in source


def test_erd_gradient_clip_uses_trainer_config() -> None:
    model_config = Path("configs/model/smart_flow.yaml").read_text(encoding="utf-8")
    assert not re.search(r"^    gradient_clip_val:", model_config, re.MULTILINE)

    for path in (
        Path("configs/experiment/self_forced_npfm.yaml"),
        Path("configs/experiment/erd_finetune.yaml"),
    ):
        config = path.read_text(encoding="utf-8")
        assert re.search(r"^  gradient_clip_val: 1\.0$", config, re.MULTILINE), path

    run_source = Path("src/entrypoints/run.py").read_text(encoding="utf-8")
    assert (
        'cfg.trainer.get("gradient_clip_val") if self_forced_enabled else None'
        in run_source
    )
    assert re.search(
        r"gradient_clip_val=\(\s*None\s*if self_forced_enabled\s*"
        r'else cfg\.trainer\.get\("gradient_clip_val"\)\s*\)',
        run_source,
    )


def test_canonical_flow_horizon_and_sampling_steps_have_one_config_source() -> None:
    config = Path("configs/model/smart_flow.yaml").read_text(encoding="utf-8")
    assert (
        len(re.findall(r"^  flow_window_steps: 20$", config, flags=re.MULTILINE)) == 1
    )
    assert len(re.findall(r"^  sample_steps: 16$", config, flags=re.MULTILINE)) == 1
    assert not re.search(r"^    flow_window_steps:", config, flags=re.MULTILINE)
    assert not re.search(r"^      sample_steps:", config, flags=re.MULTILINE)


def test_no_slip_ratios_have_one_model_level_config_source() -> None:
    config = Path("configs/model/smart_flow.yaml").read_text(encoding="utf-8")
    for option, value in (
        ("control_vehicle_no_slip_point_ratio", "0.2289518863"),
        ("control_cyclist_no_slip_point_ratio", "0.0495847873"),
    ):
        assert (
            len(re.findall(rf"^  {option}: {re.escape(value)}$", config, re.MULTILINE))
            == 1
        )
        assert len(re.findall(rf"^\s+{option}:", config, re.MULTILINE)) == 1


def test_trainer_policy_is_fixed_internally() -> None:
    source = Path("src/entrypoints/run.py").read_text(encoding="utf-8")
    for expected in (
        "strategy = DDPStrategy(",
        "find_unused_parameters=self_forced_enabled",
        "timeout=timedelta(seconds=14_400)",
        "num_sanity_val_steps=0",
        "use_distributed_sampler=False",
        "sync_batchnorm=False",
        "gradient_as_bucket_view=True",
        "limit_train_batches=1.0",
        "limit_test_batches=1.0",
        "log_every_n_steps=1",
    ):
        assert expected in source

    for path in Path("configs").rglob("*.yaml"):
        config = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*strategy:\s*", config, re.MULTILINE), path


def test_trainer_logging_interval_is_not_configurable() -> None:
    config_paths = [
        Path("configs/trainer/default.yaml"),
        *Path("configs/experiment").glob("*.yaml"),
    ]
    for path in config_paths:
        config = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*log_every_n_steps:\s*", config, re.MULTILINE), path


def test_learning_rate_horizon_comes_from_trainer_max_epochs() -> None:
    source = Path("src/models/smart_flow.py").read_text(encoding="utf-8")
    assert "lr_total_epochs = int(self.trainer.max_epochs)" in source


def test_agent_token_asset_is_absent() -> None:
    assert not Path("src/tokens/agent_tokens.pkl").exists()
    assert "agent_tokens" not in Path("assets/manifest.json").read_text(
        encoding="utf-8"
    )
