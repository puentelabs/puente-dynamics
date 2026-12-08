# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

from __future__ import annotations

import numpy as np
import pytest

from puente_dynamics.cpu_bitpack import (
    evolve_packed_from_dense,
    pack_row,
    step_packed,
    step_packed_vectorized,
    unpack_row,
)
from puente_dynamics.cpu_oracle import BoundaryMode, FixedBoundary, evolve, singleton_row, step_row


WIDTHS = [1, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129]


def test_pack_unpack_roundtrip() -> None:
    for width in WIDTHS:
        row = [(i * 3 + 1) % 2 for i in range(width)]
        assert unpack_row(pack_row(row), width) == row


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("rule", [0, 30, 90, 110, 150, 204, 255])
def test_vectorized_matches_oracle_periodic(width: int, rule: int) -> None:
    row = singleton_row(width) if width > 0 else []
    if width >= 8:
        row = [(i % 3 == 0) * 1 for i in range(width)]
    words = pack_row(row)
    got = unpack_row(step_packed_vectorized(rule, words, width), width)
    assert got == step_row(rule, row, mode=BoundaryMode.PERIODIC)


@pytest.mark.parametrize("width", [31, 32, 33, 63, 64, 65])
@pytest.mark.parametrize("rule", [30, 90, 150])
def test_vectorized_matches_oracle_fixed(width: int, rule: int) -> None:
    row = [(i % 2) for i in range(width)]
    fixed = FixedBoundary(left=1, right=0)
    words = pack_row(row)
    got = unpack_row(
        step_packed_vectorized(rule, words, width, mode=BoundaryMode.FIXED, fixed=fixed),
        width,
    )
    assert got == step_row(rule, row, mode=BoundaryMode.FIXED, fixed=fixed)


def test_all_rules_one_step_width64() -> None:
    width = 64
    row = [(i * 5 + 2) % 2 for i in range(width)]
    words = pack_row(row)
    for rule in range(256):
        got = unpack_row(step_packed_vectorized(rule, words, width), width)
        assert got == step_row(rule, row)


def test_evolve_packed_matches_oracle() -> None:
    width = 65
    row = singleton_row(width)
    for gens in (0, 1, 17):
        assert evolve_packed_from_dense(30, row, gens) == evolve(30, row, gens)


def test_dirty_high_bits_ignored() -> None:
    width = 33
    row = singleton_row(width)
    words = pack_row(row)
    words = words.copy()
    # Unused bits are 33..63 for width 33 (valid sites use bits 0..32).
    words[-1] |= np.uint64(~((np.uint64(1) << np.uint64(33)) - np.uint64(1)))
    got = unpack_row(step_packed(30, words, width), width)
    assert got == step_row(30, row)
