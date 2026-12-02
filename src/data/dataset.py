# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

import pickle
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from torch_geometric.data import Dataset

from src.logging.ranked import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def is_cache_sample_path(path: Path) -> bool:
    """Return whether a path is a visible SMART cache sample."""

    return path.name[:1] != "." and path.suffix == ".pkl" and path.is_file()


def _dataset_roots(
    raw_dir: str | Path | Sequence[str | Path],
) -> list[Path]:
    values = (raw_dir,) if isinstance(raw_dir, (str, Path)) else tuple(raw_dir)
    if not values:
        raise ValueError("At least one dataset directory must be provided.")
    return [Path(value) for value in values]


def _sample_paths(root: Path) -> list[str]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {root}")
    samples = filter(is_cache_sample_path, root.iterdir())
    return [entry.as_posix() for entry in sorted(samples)]


def _read_sample(path: str) -> Any:
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


class MultiDataset(Dataset):
    def __init__(
        self,
        raw_dir: str | Path | Sequence[str | Path],
        transform: Callable | None,
        tfrecord_dir: str | None = None,
    ) -> None:
        raw_dirs = _dataset_roots(raw_dir)
        self._sample_files = [
            sample
            for dataset_root in raw_dirs
            for sample in _sample_paths(dataset_root)
        ]

        self._record_root = None if tfrecord_dir is None else Path(tfrecord_dir)
        if self._record_root is not None and not self._record_root.exists():
            raise FileNotFoundError(
                f"TFRecord directory does not exist: {self._record_root}"
            )
        if not self._sample_files:
            raise FileNotFoundError(f"No cached samples found under: {raw_dirs}")

        raw_label = ", ".join(path.as_posix() for path in raw_dirs)
        log.info(f"Length of {raw_label} dataset is {len(self._sample_files)}")
        super().__init__(None, transform)

    def get(self, idx: int):
        """Load one cached scenario and attach its optional source record."""

        sample = _read_sample(self._sample_files[idx])
        if self._record_root is not None:
            record_name = sample["scenario_id"] + ".tfrecords"
            sample["tfrecord_path"] = self._record_root.joinpath(record_name).as_posix()
        return sample

    def len(self) -> int:
        """Return the number of discovered cache samples."""

        return len(self._sample_files)

    @property
    def raw_paths(self) -> list[str]:
        """Expose cache paths for the repository's samplers and metadata."""

        return self._sample_files
