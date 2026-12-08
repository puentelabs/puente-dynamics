# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Wolfram elementary CA rule tables (CPU oracle primitives)."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable


def neighborhood_code(left: int, center: int, right: int) -> int:
    """Map (L,C,R) bits to Wolfram neighborhood index 0..7 (000 .. 111)."""
    return ((left & 1) << 2) | ((center & 1) << 1) | (right & 1)


def apply_rule_bits(rule: int, left: int, center: int, right: int) -> int:
    """Evaluate elementary rule `rule` (0..255) on a neighborhood."""
    if not 0 <= rule <= 255:
        raise ValueError(f"rule must be in 0..255, got {rule}")
    return (rule >> neighborhood_code(left, center, right)) & 1


@lru_cache(maxsize=256)
def rule_table(rule: int) -> tuple[int, ...]:
    """Return length-8 tuple: output for neighborhoods 0..7."""
    if not 0 <= rule <= 255:
        raise ValueError(f"rule must be in 0..255, got {rule}")
    return tuple((rule >> n) & 1 for n in range(8))


def rule30_formula(left: int, center: int, right: int) -> int:
    """Canonical Rule 30: left XOR (center OR right)."""
    return (left & 1) ^ ((center & 1) | (right & 1))


def validate_rule30_table() -> None:
    """Sanity check that Wolfram rule 30 matches the Boolean formula."""
    for n in range(8):
        left, center, right = (n >> 2) & 1, (n >> 1) & 1, n & 1
        if apply_rule_bits(30, left, center, right) != rule30_formula(left, center, right):
            raise AssertionError(f"Rule 30 mismatch at neighborhood {n:03b}")


def all_rule_outputs() -> Iterable[tuple[int, tuple[int, ...]]]:
    for rule in range(256):
        yield rule, rule_table(rule)
