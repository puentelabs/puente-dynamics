# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Cancellation and memory ceilings (task T1.55)."""

from __future__ import annotations

import threading
from dataclasses import dataclass


class CancelledError(RuntimeError):
    pass


class MemoryCeilingError(RuntimeError):
    pass


@dataclass
class CancelToken:
    """Thread-safe cooperative cancellation flag."""

    _event: threading.Event = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_event", threading.Event())

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        """Clear cancellation so the token can be reused after a stop."""
        self._event.clear()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise CancelledError("operation cancelled")


@dataclass(frozen=True)
class MemoryGuards:
    """Host/device buffer ceilings in bytes. ``None`` = unlimited."""

    max_host_bytes: int | None = None
    max_device_bytes: int | None = None

    def check_host(self, nbytes: int) -> None:
        if self.max_host_bytes is not None and nbytes > self.max_host_bytes:
            raise MemoryCeilingError(
                f"host buffer {nbytes} exceeds ceiling {self.max_host_bytes}"
            )

    def check_device(self, nbytes: int) -> None:
        if self.max_device_bytes is not None and nbytes > self.max_device_bytes:
            raise MemoryCeilingError(
                f"device buffer {nbytes} exceeds ceiling {self.max_device_bytes}"
            )


def words_nbytes(nwords: int, *, word_bytes: int = 8) -> int:
    return int(nwords) * int(word_bytes)


__all__ = [
    "CancelToken",
    "CancelledError",
    "MemoryCeilingError",
    "MemoryGuards",
    "words_nbytes",
]
