# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
#
# Adapted from lightning-hydra-template
# (https://github.com/ashleve/lightning-hydra-template),
# Copyright (c) 2021 ashleve, MIT License (licenses/LIGHTNING_HYDRA_TEMPLATE_LICENSE).

from __future__ import annotations

import logging
from collections.abc import Mapping

from lightning_utilities.core.rank_zero import rank_prefixed_message, rank_zero_only


def _require_current_rank() -> int:
    value = getattr(rank_zero_only, "rank", None)
    if value is None:
        raise RuntimeError("The `rank_zero_only.rank` needs to be set before use")
    return value


class RankedLogger(logging.LoggerAdapter):
    """Prefix messages with the distributed rank and optionally filter ranks."""

    def __init__(
        self,
        name=__name__,
        rank_zero_only=False,
        extra: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(logging.getLogger(name), extra)
        self.rank_zero_only = rank_zero_only

    def _accepts_rank(self, current_rank: int, requested_rank: int | None) -> bool:
        if self.rank_zero_only:
            return current_rank == 0
        return requested_rank is None or requested_rank == current_rank

    def log(
        self,
        level: int,
        msg: str,
        *args,
        rank: int | None = None,
        **kwargs,
    ) -> None:
        if not self.isEnabledFor(level):
            return

        msg, kwargs = self.process(msg, kwargs)
        current_rank = _require_current_rank()
        ranked_message = rank_prefixed_message(msg, current_rank)
        if self._accepts_rank(current_rank, rank):
            self.logger.log(level, ranked_message, *args, **kwargs)
