# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Spacetime extractors: row, column, diagonal, region (task T1.31)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from puente_dynamics.cpu_oracle import (
    BoundaryMode,
    Driver,
    ExpandingState,
    FixedBoundary,
    evolve,
)


@dataclass(frozen=True)
class Spacetime:
    """Dense spacetime diagram with absolute x origin.

    ``cells[t][i]`` is site ``x0 + i`` at generation ``t``.
    For expanding histories, each row may have a different width/x0; use
    ``frames`` instead of assuming a rectangular grid.
    """

    cells: list[list[int]]
    x0: int = 0
    mode: str = BoundaryMode.PERIODIC.value


@dataclass(frozen=True)
class ExpandingFrame:
    state: ExpandingState


def record_spacetime(
    rule: int,
    initial: Sequence[int],
    generations: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
    driver: Driver | None = None,
    x0: int = 0,
    background: int = 0,
) -> Spacetime | list[ExpandingFrame]:
    """Record t=0..generations inclusive using the CPU oracle."""
    hist = evolve(
        rule,
        initial,
        generations,
        mode=mode,
        fixed=fixed,
        driver=driver,
        keep_history=True,
        x0=x0,
        background=background,
    )
    if mode is BoundaryMode.EXPANDING:
        assert isinstance(hist, list)
        return [ExpandingFrame(s) for s in hist]  # type: ignore[misc]
    assert isinstance(hist, list) and hist and isinstance(hist[0], list)
    return Spacetime(cells=hist, x0=x0, mode=mode.value)  # type: ignore[arg-type]


def extract_row(st: Spacetime, t: int) -> list[int]:
    if not 0 <= t < len(st.cells):
        raise IndexError(f"t={t} out of range 0..{len(st.cells)-1}")
    return list(st.cells[t])


def extract_column(st: Spacetime, x: int) -> list[int]:
    """Column at absolute site ``x`` for all recorded times (fixed-width only)."""
    i = x - st.x0
    w = len(st.cells[0]) if st.cells else 0
    if not 0 <= i < w:
        raise IndexError(f"x={x} outside window [{st.x0}, {st.x0 + w})")
    return [row[i] for row in st.cells]


def extract_diagonal(
    st: Spacetime,
    *,
    x_start: int,
    t_start: int = 0,
    slope: int = 1,
    length: int | None = None,
) -> list[int]:
    """Sample ``cells[t_start+k][x_start - x0 + slope*k]`` for k=0..length-1.

    Default ``slope=1`` is the SE diagonal (x increases with t). Use ``slope=-1``
    for SW. Fixed-width rectangular spacetime only.
    """
    if not st.cells:
        return []
    w = len(st.cells[0])
    tmax = len(st.cells)
    out: list[int] = []
    k = 0
    while True:
        t = t_start + k
        i = (x_start - st.x0) + slope * k
        if t >= tmax or i < 0 or i >= w:
            break
        out.append(st.cells[t][i])
        k += 1
        if length is not None and k >= length:
            break
    return out


def extract_region(
    st: Spacetime,
    *,
    t0: int,
    t1: int,
    x0: int,
    x1: int,
) -> list[list[int]]:
    """Inclusive-exclusive region ``[t0, t1) × [x0, x1)`` in absolute coords."""
    if t0 < 0 or t1 > len(st.cells) or t0 > t1:
        raise IndexError("invalid time range")
    i0 = x0 - st.x0
    i1 = x1 - st.x0
    w = len(st.cells[0]) if st.cells else 0
    if i0 < 0 or i1 > w or i0 > i1:
        raise IndexError("invalid spatial range")
    return [row[i0:i1] for row in st.cells[t0:t1]]


def expanding_cell_at(frames: list[ExpandingFrame], t: int, x: int) -> int:
    """Read absolute site ``x`` at generation ``t`` from an expanding history."""
    if not 0 <= t < len(frames):
        raise IndexError("t out of range")
    s = frames[t].state
    i = x - s.x0
    if 0 <= i < len(s.row):
        return s.row[i] & 1
    return s.background & 1


__all__ = [
    "ExpandingFrame",
    "Spacetime",
    "expanding_cell_at",
    "extract_column",
    "extract_diagonal",
    "extract_region",
    "extract_row",
    "record_spacetime",
]
