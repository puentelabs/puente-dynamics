# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

from __future__ import annotations

from puente_dynamics.lop3 import (
    apply_lop3_bits,
    imm_lut_for_rule,
    rule30_imm_lut,
    rule90_imm_lut,
    verify_wolfram_equals_lop3,
)
from puente_dynamics.rules import apply_rule_bits


def test_imm_lut_equals_wolfram_rule_number() -> None:
    for rule in range(256):
        assert imm_lut_for_rule(rule) == rule


def test_all_256_lop3_match_wolfram() -> None:
    for rule in range(256):
        verify_wolfram_equals_lop3(rule)


def test_rule30_boolean_construction() -> None:
    assert rule30_imm_lut() == 30
    for n in range(8):
        left, center, right = (n >> 2) & 1, (n >> 1) & 1, n & 1
        assert apply_lop3_bits(30, left, center, right) == apply_rule_bits(
            30, left, center, right
        )


def test_rule90_boolean_construction() -> None:
    assert rule90_imm_lut() == 90
