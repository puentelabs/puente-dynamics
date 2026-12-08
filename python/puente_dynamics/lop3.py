# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Host-side PTX lop3.b32 immLut helpers (Wolfram-compatible operand order)."""

from __future__ import annotations

from puente_dynamics.rules import apply_rule_bits, rule_table

# NVIDIA PTX ISA constants for immLut construction.
_TA, _TB, _TC = 0xF0, 0xCC, 0xAA


def imm_lut_for_rule(rule: int) -> int:
    """Return lop3 immLut when operands are (left, center, right) = (a, b, c)."""
    if not 0 <= rule <= 255:
        raise ValueError(f"rule must be in 0..255, got {rule}")
    # With that operand order, immLut equals the Wolfram rule number.
    return rule & 0xFF


def imm_lut_from_boolean(fn) -> int:
    """Build immLut by evaluating fn on PTX constants (ta, tb, tc)."""
    return int(fn(_TA, _TB, _TC)) & 0xFF


def apply_lop3_bits(imm_lut: int, a: int, b: int, c: int) -> int:
    """Evaluate lop3 truth table on single bits a,b,c."""
    n = ((a & 1) << 2) | ((b & 1) << 1) | (c & 1)
    return (imm_lut >> n) & 1


def rule30_imm_lut() -> int:
    return imm_lut_from_boolean(lambda a, b, c: a ^ (b | c))


def rule90_imm_lut() -> int:
    return imm_lut_from_boolean(lambda a, b, c: a ^ c)


def verify_wolfram_equals_lop3(rule: int) -> None:
    imm = imm_lut_for_rule(rule)
    for n in range(8):
        left, center, right = (n >> 2) & 1, (n >> 1) & 1, n & 1
        if apply_lop3_bits(imm, left, center, right) != apply_rule_bits(
            rule, left, center, right
        ):
            raise AssertionError(f"LOP3 mismatch for rule {rule} at {n:03b}")
        if apply_lop3_bits(imm, left, center, right) != rule_table(rule)[n]:
            raise AssertionError(f"table mismatch for rule {rule} at {n:03b}")
