# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Pure-Python state-graph verifier vs production (T2.15)."""

from __future__ import annotations

import pytest

from puente_dynamics import state_graph as prod
from puente_dynamics.state_graph_verify import (
    image_word_count_pure,
    is_surjective_pure,
    ring_next_states_pure,
    ring_structure_pure,
    shortest_forbidden_word_pure,
    verify_against_production,
)


@pytest.mark.parametrize("width", [1, 3, 5, 7])
def test_pure_ring_next_matches_production(width):
    for rule in (0, 30, 90, 110, 150, 204):
        assert ring_next_states_pure(rule, width) == [
            int(x) for x in prod.ring_next_states(rule, width)
        ]


def test_verify_against_production_sampled():
    summary = verify_against_production(
        rules=[0, 30, 45, 90, 110, 150, 204],
        widths=[4, 6, 8],
        image_ns=[0, 2, 4, 6],
    )
    assert summary["ok"] is True
    assert summary["checks"] > 0


def test_verify_all_rules_image_and_surjectivity():
    for rule in range(256):
        for n in range(0, 7):
            assert image_word_count_pure(rule, n) == prod.image_word_count(rule, n)
        assert shortest_forbidden_word_pure(rule) == prod.shortest_forbidden_word(rule)
        assert is_surjective_pure(rule) == prod.is_surjective(rule)


@pytest.mark.parametrize("width", [5, 8])
def test_ring_structure_all_rules_pure(width):
    for rule in range(256):
        got = prod.ring_structure(rule, width)
        ref = ring_structure_pure(rule, width)
        assert got.n_cycles == ref.n_cycles
        assert got.cycle_periods == ref.cycle_periods
        assert got.max_transient == ref.max_transient
        assert got.basin_sizes == ref.basin_sizes
