"""Pure-Python elementary CA oracle (correctness reference).

Not optimized. Bit-packed and CUDA backends must match this semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Sequence

from puente_dynamics.rules import rule_table


class BoundaryMode(str, Enum):
    PERIODIC = "periodic"
    FIXED = "fixed"
    DRIVEN = "driven"


Driver = Callable[[int, str], int]  # (generation, "left"|"right") -> bit


@dataclass(frozen=True)
class FixedBoundary:
    left: int = 0
    right: int = 0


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


def evolve(
    rule: int,
    initial: Sequence[int],
    generations: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
    driver: Driver | None = None,
    keep_history: bool = False,
) -> list[int] | list[list[int]]:
    """Evolve `generations` steps from `initial` at t=0.

    If keep_history is False, return only the final row.
    If True, return rows for t=0..generations inclusive.
    """
    if generations < 0:
        raise ValueError("generations must be >= 0")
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


__all__ = [
    "BoundaryMode",
    "Driver",
    "FixedBoundary",
    "evolve",
    "singleton_row",
    "step_row",
]
