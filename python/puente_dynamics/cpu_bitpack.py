# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Bit-packed CPU elementary CA (uint64 words, LSB = lowest site index).

Matches `cpu_oracle.step_row` / `evolve` semantics. See `docs/COORDINATES.md`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from puente_dynamics.cpu_oracle import (
    BoundaryMode,
    Driver,
    ExpandingState,
    FixedBoundary,
    step_expanding,
    step_row,
)
from puente_dynamics.rules import rule_table

WORD_BITS = 64
UINT64 = np.uint64


def words_for_width(width: int) -> int:
    if width < 0:
        raise ValueError("width must be >= 0")
    return (width + WORD_BITS - 1) // WORD_BITS


def pack_row(row: Sequence[int], *, dtype=UINT64) -> np.ndarray:
    """Pack a dense 0/1 row into little-endian site-order words (LSB = site 0 of word)."""
    w = len(row)
    nwords = words_for_width(w)
    dt = np.dtype(dtype)
    scalar = dt.type
    out = np.zeros(nwords, dtype=dt)
    bits = int(dt.itemsize * 8)
    for i, bit in enumerate(row):
        if bit & 1:
            out[i // bits] |= scalar(1) << (i % bits)
    return out


def unpack_row(words: np.ndarray, width: int) -> list[int]:
    """Unpack packed words to a dense 0/1 list of length `width`."""
    if width < 0:
        raise ValueError("width must be >= 0")
    bits = int(words.dtype.itemsize * 8)
    row = [0] * width
    for i in range(width):
        row[i] = int((int(words[i // bits]) >> (i % bits)) & 1)
    return row


def _mask_width(width: int, dtype=UINT64) -> tuple[np.ndarray, int]:
    """Return zeroed words shaped for width and a mask for the final partial word."""
    nwords = words_for_width(width)
    bits = int(np.dtype(dtype).itemsize * 8)
    rem = width % bits
    if rem == 0 and width > 0:
        last_mask = dtype(~dtype(0))
    elif width == 0:
        last_mask = dtype(0)
    else:
        last_mask = dtype((dtype(1) << rem) - dtype(1))
    return np.zeros(nwords, dtype=dtype), int(last_mask) if nwords else 0


def _apply_last_mask(words: np.ndarray, width: int) -> None:
    bits = int(words.dtype.itemsize * 8)
    rem = width % bits
    if rem and words.size:
        words[-1] &= words.dtype.type((words.dtype.type(1) << rem) - words.dtype.type(1))


def step_packed(
    rule: int,
    words: np.ndarray,
    width: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
    driver: Driver | None = None,
    generation: int = 0,
    vectorized: bool = True,
) -> np.ndarray:
    """Advance one generation on a packed row; returns a new packed array."""
    if width == 0:
        return words.copy()
    if words.ndim != 1:
        raise ValueError("words must be 1-D")
    need = words_for_width(width)
    if words.size != need:
        raise ValueError(f"expected {need} words for width {width}, got {words.size}")

    if (
        vectorized
        and mode in (BoundaryMode.PERIODIC, BoundaryMode.FIXED)
        and driver is None
        and words.dtype == np.uint64
    ):
        return step_packed_vectorized(rule, words, width, mode=mode, fixed=fixed)

    dense = unpack_row(words, width)
    nxt = step_row(
        rule,
        dense,
        mode=mode,
        fixed=fixed,
        driver=driver,
        generation=generation,
    )
    return pack_row(nxt, dtype=words.dtype)


def step_packed_vectorized(
    rule: int,
    words: np.ndarray,
    width: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
) -> np.ndarray:
    """Bit-parallel step for periodic or constant fixed boundaries (uint64).

    Driven boundaries are not supported here; use `step_packed`.
    """
    if mode is BoundaryMode.DRIVEN:
        raise ValueError("use step_packed for driven boundaries")
    if width == 0:
        return words.copy()
    bits = int(words.dtype.itemsize * 8)
    if bits != 64:
        raise ValueError("vectorized path currently requires uint64")
    nwords = words.size
    table = rule_table(rule)
    fixed = fixed or FixedBoundary()

    center = words.astype(UINT64, copy=True)
    _apply_last_mask(center, width)
    # Neighbor bits inside the same word.
    left_same = center << UINT64(1)
    right_same = center >> UINT64(1)

    # Bits crossing word boundaries: site 0 of word i needs MSB of word i-1 as left;
    # site 63 needs LSB of word i+1 as right.
    left_cross = np.zeros(nwords, dtype=UINT64)
    right_cross = np.zeros(nwords, dtype=UINT64)
    if nwords >= 2:
        left_cross[1:] = center[:-1] >> UINT64(bits - 1)
        right_cross[:-1] = (center[1:] & UINT64(1)) << UINT64(bits - 1)

    if mode is BoundaryMode.PERIODIC:
        left_cross[0] = center[-1] >> UINT64(bits - 1)
        # For partial last word, the true left of site 0 is bit (width-1), not bit 63.
        rem = width % bits
        if rem:
            left_cross[0] = (center[-1] >> UINT64(rem - 1)) & UINT64(1)
        right_cross[-1] = (center[0] & UINT64(1)) << UINT64(bits - 1)
        if rem:
            # right of last valid bit comes from site 0 → place at bit rem-1 of last word
            right_cross[-1] = (center[0] & UINT64(1)) << UINT64(rem - 1)
    else:
        # FIXED: ghost left of site 0 / right of site width-1 are constants.
        left_bit = UINT64(fixed.left & 1)
        right_bit = UINT64(fixed.right & 1)
        left_cross[0] = left_bit  # contributes to site 0 via left_same's missing LSB path
        rem = width % bits
        last_pos = (rem - 1) if rem else (bits - 1)
        right_cross[-1] = right_bit << UINT64(last_pos)

    left = left_same | left_cross
    right = right_same | right_cross

    # For FIXED, site 0's left must be the ghost, not center<<1's empty LSB — left_cross
    # supplies bit 0. Clear accidental bit from << when needed: left_same already has 0
    # at LSB, OR with left_cross sets it. Good.
    # Site width-1 right: right_same may pull from unused high bits; mask after.

    out = np.zeros(nwords, dtype=UINT64)
    # Evaluate rule bitwise via neighborhood LUT expansion over 8 masks.
    # Build for each neighborhood bit pattern the positions matching (L,C,R).
    for n, bit in enumerate(table):
        if not bit:
            continue
        l = UINT64((n >> 2) & 1)
        c = UINT64((n >> 1) & 1)
        r = UINT64(n & 1)
        # Positions where left/center/right bits equal (l,c,r):
        # For a bitplane, equality to 1 is the plane; equality to 0 is complement.
        lm = left if l else ~left
        cm = center if c else ~center
        rm = right if r else ~right
        out |= lm & cm & rm

    _apply_last_mask(out, width)
    return out


def evolve_packed(
    rule: int,
    initial_words: np.ndarray,
    width: int,
    generations: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
    driver: Driver | None = None,
    vectorized: bool = True,
) -> np.ndarray:
    """Evolve a packed row `generations` steps; return final packed words."""
    if generations < 0:
        raise ValueError("generations must be >= 0")
    words = initial_words.copy()
    use_vec = (
        vectorized
        and mode in (BoundaryMode.PERIODIC, BoundaryMode.FIXED)
        and driver is None
        and words.dtype == np.uint64
    )
    for t in range(generations):
        if use_vec:
            words = step_packed_vectorized(rule, words, width, mode=mode, fixed=fixed)
        else:
            words = step_packed(
                rule,
                words,
                width,
                mode=mode,
                fixed=fixed,
                driver=driver,
                generation=t,
            )
    return words


def evolve_packed_from_dense(
    rule: int,
    initial: Sequence[int],
    generations: int,
    **kwargs,
) -> list[int]:
    """Convenience: dense in → packed evolve → dense out."""
    width = len(initial)
    words = pack_row(initial)
    final = evolve_packed(rule, words, width, generations, **kwargs)
    return unpack_row(final, width)


def step_expanding_packed(rule: int, state: ExpandingState) -> ExpandingState:
    """Bit-packed expanding step; semantics match `step_expanding`."""
    # Pack/unpack path keeps a single authoritative expanding oracle for M1.
    # Vectorizing dynamic width growth is deferred until CUDA batching needs it.
    return step_expanding(rule, state)


def evolve_expanding_packed(
    rule: int,
    initial: Sequence[int],
    generations: int,
    *,
    x0: int = 0,
    background: int = 0,
) -> ExpandingState:
    state = ExpandingState(
        row=[b & 1 for b in initial],
        x0=x0,
        background=background & 1,
        generation=0,
    )
    for _ in range(generations):
        state = step_expanding_packed(rule, state)
    return state


__all__ = [
    "WORD_BITS",
    "evolve_expanding_packed",
    "evolve_packed",
    "evolve_packed_from_dense",
    "pack_row",
    "step_expanding_packed",
    "step_packed",
    "step_packed_vectorized",
    "unpack_row",
    "words_for_width",
]
