# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Exhaustive elementary-rule truth table checks (CPU oracle)."""

from __future__ import annotations

from puente_dynamics.rules import apply_rule_bits, rule30_formula, rule_table, validate_rule30_table


def test_rule30_matches_formula() -> None:
    validate_rule30_table()
    for n in range(8):
        left, center, right = (n >> 2) & 1, (n >> 1) & 1, n & 1
        assert apply_rule_bits(30, left, center, right) == rule30_formula(left, center, right)


def test_all_256_tables_consistent() -> None:
    for rule in range(256):
        table = rule_table(rule)
        assert len(table) == 8
        for n in range(8):
            left, center, right = (n >> 2) & 1, (n >> 1) & 1, n & 1
            assert apply_rule_bits(rule, left, center, right) == table[n]
            assert table[n] == (rule >> n) & 1


def test_rule_bit_zero_is_neighborhood_000() -> None:
    # Rule with only bit 0 set → output 1 solely for 000.
    assert rule_table(1) == (1, 0, 0, 0, 0, 0, 0, 0)
    assert apply_rule_bits(1, 0, 0, 0) == 1
    assert apply_rule_bits(1, 1, 1, 1) == 0
