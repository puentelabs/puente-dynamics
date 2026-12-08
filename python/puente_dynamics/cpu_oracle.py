# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Pure-Python elementary CA oracle (correctness reference).

Not optimized. Bit-packed and CUDA backends must match this semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Sequence

from puente_dynamics.background import next_background
from puente_dynamics.rules import rule_table


class BoundaryMode(str, Enum):
    PERIODIC = "periodic"
    FIXED = "fixed"
    DRIVEN = "driven"
    EXPANDING = "expanding"


Driver = Callable[[int, str], int]  # (generation, "left"|"right") -> bit


@dataclass(frozen=True)
class FixedBoundary:
    left: int = 0
    right: int = 0


@dataclass(frozen=True)
class ExpandingState:
    """Finite window into an infinite line with evolving uniform exterior."""

    row: list[int]
    x0: int
    """Absolute coordinate of `row[0]`."""
    background: int
    """Uniform exterior bit valid for the current generation of `row` (t)."""
    generation: int = 0


def step_row(
    rule: int,
    row: Sequence[int],
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
    driver: Driver | None = None,
    generation: int = 0,
) -> list[int]:
    """Advance one generation for a dense 0/1 row."""
    if mode is BoundaryMode.EXPANDING:
        raise ValueError("use step_expanding for expanding boundaries")
    w = len(row)
    if w == 0:
        return []
    table = rule_table(rule)
    out = [0] * w
    fixed = fixed or FixedBoundary()

    def cell(x: int) -> int:
        if 0 <= x < w:
            return row[x] & 1
        if mode is BoundaryMode.PERIODIC:
            return row[x % w] & 1
        if mode is BoundaryMode.FIXED:
            return (fixed.left if x < 0 else fixed.right) & 1
        if mode is BoundaryMode.DRIVEN:
            if driver is None:
                raise ValueError("driven boundary requires driver")
            return driver(generation, "left" if x < 0 else "right") & 1
        raise ValueError(f"unknown boundary mode {mode}")

    for x in range(w):
        code = ((cell(x - 1) & 1) << 2) | ((cell(x) & 1) << 1) | (cell(x + 1) & 1)
        out[x] = table[code]
    return out


def step_expanding(rule: int, state: ExpandingState) -> ExpandingState:
    """Grow one cell on each side (radius-1 light cone) and advance one generation.

    Exterior cells at generation `t` equal `state.background`. After the step the
    returned background is the uniform field at generation `t+1`.
    """
    bg = state.background & 1
    if not state.row:
        # Empty support: still evolve the uniform field and open a 2-cell window of bg'.
        bg_next = next_background(rule, bg)
        # One step on an all-bg line of width 2 with bg ghosts stays bg_next.
        return ExpandingState(
            row=[bg_next, bg_next],
            x0=state.x0 - 1,
            background=bg_next,
            generation=state.generation + 1,
        )
    padded = [bg, *[b & 1 for b in state.row], bg]
    nxt = step_row(
        rule,
        padded,
        mode=BoundaryMode.FIXED,
        fixed=FixedBoundary(left=bg, right=bg),
        generation=state.generation,
    )
    return ExpandingState(
        row=nxt,
        x0=state.x0 - 1,
        background=next_background(rule, bg),
        generation=state.generation + 1,
    )


def evolve(
    rule: int,
    initial: Sequence[int],
    generations: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
    driver: Driver | None = None,
    keep_history: bool = False,
    x0: int = 0,
    background: int = 0,
) -> list[int] | list[list[int]] | ExpandingState | list[ExpandingState]:
    """Evolve `generations` steps from `initial` at t=0.

    If keep_history is False, return only the final row (or ExpandingState).
    If True, return rows / states for t=0..generations inclusive.
    """
    if generations < 0:
        raise ValueError("generations must be >= 0")
    if mode is BoundaryMode.EXPANDING:
        state = ExpandingState(
            row=[b & 1 for b in initial],
            x0=x0,
            background=background & 1,
            generation=0,
        )
        if keep_history:
            hist = [state]
            for _ in range(generations):
                state = step_expanding(rule, state)
                hist.append(state)
            return hist
        for _ in range(generations):
            state = step_expanding(rule, state)
        return state

    row = [b & 1 for b in initial]
    if keep_history:
        hist = [row]
        for t in range(generations):
            row = step_row(
                rule, row, mode=mode, fixed=fixed, driver=driver, generation=t
            )
            hist.append(row)
        return hist
    for t in range(generations):
        row = step_row(rule, row, mode=mode, fixed=fixed, driver=driver, generation=t)
    return row


def singleton_row(width: int, center: int | None = None) -> list[int]:
    """White row with a single black cell."""
    if width <= 0:
        raise ValueError("width must be positive")
    c = width // 2 if center is None else center
    if not 0 <= c < width:
        raise ValueError("center out of range")
    row = [0] * width
    row[c] = 1
    return row


def alternating_driver(period: int = 2, phase: int = 0) -> Driver:
    """Left/right ghosts follow `(t + phase) % period == 0` (1) else 0."""

    def _driver(generation: int, side: str) -> int:
        del side
        return 1 if (generation + phase) % period == 0 else 0

    return _driver


__all__ = [
    "BoundaryMode",
    "Driver",
    "ExpandingState",
    "FixedBoundary",
    "alternating_driver",
    "evolve",
    "singleton_row",
    "step_expanding",
    "step_row",
]
