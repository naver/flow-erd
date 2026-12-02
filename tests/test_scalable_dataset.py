# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

import pickle

import pytest

from src.data.dataset import MultiDataset, is_cache_sample_path


def _write_pickle(path, payload):
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def test_multi_dataset_ignores_hidden_metadata_pickle(tmp_path):
    _write_pickle(tmp_path / ".flow_erd_memory_balanced_metadata_v1.pkl", {"entries": []})
    _write_pickle(tmp_path / "scenario_b.pkl", {"scenario_id": "scenario_b"})
    _write_pickle(tmp_path / "scenario_a.pkl", {"scenario_id": "scenario_a"})
    (tmp_path / "notes.txt").write_text("not a SMART cache sample")

    dataset = MultiDataset(str(tmp_path), transform=None)

    assert dataset.len() == 2
    assert [path.split("/")[-1] for path in dataset.raw_paths] == [
        "scenario_a.pkl",
        "scenario_b.pkl",
    ]
    assert dataset.get(0)["scenario_id"] == "scenario_a"


def test_cache_sample_path_filter_requires_visible_pickle_file(tmp_path):
    visible_sample = tmp_path / "scenario.pkl"
    hidden_metadata = tmp_path / ".flow_erd_memory_balanced_metadata_v1.pkl"
    sidecar = tmp_path / "notes.txt"
    subdir = tmp_path / "nested.pkl"

    visible_sample.write_bytes(b"sample")
    hidden_metadata.write_bytes(b"metadata")
    sidecar.write_text("not a pickle")
    subdir.mkdir()

    assert is_cache_sample_path(visible_sample)
    assert not is_cache_sample_path(hidden_metadata)
    assert not is_cache_sample_path(sidecar)
    assert not is_cache_sample_path(subdir)


def test_multi_dataset_preserves_root_order_and_sorts_within_each_root(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _write_pickle(first / "z.pkl", {"scenario_id": "first-z"})
    _write_pickle(first / "a.pkl", {"scenario_id": "first-a"})
    _write_pickle(second / "b.pkl", {"scenario_id": "second-b"})
    _write_pickle(second / "a.pkl", {"scenario_id": "second-a"})

    dataset = MultiDataset([first, second], transform=None)

    assert [dataset.get(index)["scenario_id"] for index in range(dataset.len())] == [
        "first-a",
        "first-z",
        "second-a",
        "second-b",
    ]


def test_multi_dataset_preserves_payload_and_applies_transform(tmp_path):
    payload = {"scenario_id": "scene", "nested": {"values": [3, 1, 4]}}
    _write_pickle(tmp_path / "scene.pkl", payload)

    dataset = MultiDataset(
        tmp_path,
        transform=lambda sample: {**sample, "transformed": True},
    )

    assert dataset.get(0) == payload
    assert dataset[0] == {**payload, "transformed": True}


def test_multi_dataset_adds_expected_tfrecord_path(tmp_path):
    cache_dir = tmp_path / "cache"
    tfrecord_dir = tmp_path / "tfrecords"
    cache_dir.mkdir()
    tfrecord_dir.mkdir()
    _write_pickle(cache_dir / "scene.pkl", {"scenario_id": "scene"})

    dataset = MultiDataset(
        cache_dir,
        transform=None,
        tfrecord_dir=tfrecord_dir.as_posix(),
    )

    assert dataset.get(0) == {
        "scenario_id": "scene",
        "tfrecord_path": (tfrecord_dir / "scene.tfrecords").as_posix(),
    }


@pytest.mark.parametrize(
    ("raw_dir_factory", "error_type", "message"),
    [
        (
            lambda root: [],
            ValueError,
            "At least one dataset directory must be provided.",
        ),
        (
            lambda root: root / "missing",
            FileNotFoundError,
            "Dataset directory does not exist:",
        ),
        (
            lambda root: root / "sample.pkl",
            NotADirectoryError,
            "Dataset path is not a directory:",
        ),
        (
            lambda root: root / "empty",
            FileNotFoundError,
            "No cached samples found under:",
        ),
    ],
)
def test_multi_dataset_rejects_invalid_cache_roots(
    tmp_path,
    raw_dir_factory,
    error_type,
    message,
):
    (tmp_path / "sample.pkl").write_bytes(b"not used")
    (tmp_path / "empty").mkdir()

    with pytest.raises(error_type, match=message):
        MultiDataset(raw_dir_factory(tmp_path), transform=None)


def test_multi_dataset_rejects_missing_tfrecord_root(tmp_path):
    _write_pickle(tmp_path / "scene.pkl", {"scenario_id": "scene"})

    with pytest.raises(FileNotFoundError, match="TFRecord directory does not exist:"):
        MultiDataset(
            tmp_path,
            transform=None,
            tfrecord_dir=(tmp_path / "missing").as_posix(),
        )
