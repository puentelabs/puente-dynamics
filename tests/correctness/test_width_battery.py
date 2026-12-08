# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Formal width battery (task T1.41): 31/32/33/63/64/65 vs oracle."""

from __future__ import annotations

import pytest

from puente_dynamics.cpu_bitpack import evolve_packed_from_dense, pack_row, step_packed_vectorized, unpack_row
from puente_dynamics.cpu_oracle import BoundaryMode, FixedBoundary, evolve, step_row

WIDTHS = [31, 32, 33, 63, 64, 65]
RULES = [0, 30, 90, 110, 150, 204, 255]


def _pattern(width: int) -> list[int]:
    return [((i * 7) ^ (i >> 2)) & 1 for i in range(width)]


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("rule", RULES)
def test_one_step_periodic_width_battery(width: int, rule: int) -> None:
    row = _pattern(width)
    got = unpack_row(step_packed_vectorized(rule, pack_row(row), width), width)
    assert got == step_row(rule, row, mode=BoundaryMode.PERIODIC)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("rule", RULES)
def test_one_step_fixed_width_battery(width: int, rule: int) -> None:
    row = _pattern(width)
    fixed = FixedBoundary(1, 0)
    got = unpack_row(
        step_packed_vectorized(rule, pack_row(row), width, mode=BoundaryMode.FIXED, fixed=fixed),
        width,
    )
    assert got == step_row(rule, row, mode=BoundaryMode.FIXED, fixed=fixed)


@pytest.mark.parametrize("width", WIDTHS)
def test_multi_gen_evolve_width_battery(width: int) -> None:
    row = _pattern(width)
    assert evolve_packed_from_dense(30, row, 19) == evolve(30, row, 19)


def test_all_256_rules_at_boundary_widths() -> None:
    for width in (32, 33, 64, 65):
        row = _pattern(width)
        words = pack_row(row)
        for rule in range(256):
            got = unpack_row(step_packed_vectorized(rule, words, width), width)
            assert got == step_row(rule, row)
