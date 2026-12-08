# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Uniform infinite-background evolution for elementary CA.

A spatially constant background bit `b` maps to neighborhood `(b,b,b)`:
code 0 if `b=0`, code 7 if `b=1`. Many rules fix white vacuum (`bit0=0`);
odd rules send white→black on the next tick.
"""

from __future__ import annotations

from puente_dynamics.rules import rule_table


def next_background(rule: int, bit: int) -> int:
    """Evolve a uniform infinite configuration one generation."""
    b = bit & 1
    code = 7 if b else 0
    return rule_table(rule)[code]


def background_orbit(rule: int, bit: int = 0, steps: int = 1) -> list[int]:
    """Return `[b0, b1, …, b_steps]` under uniform evolution."""
    if steps < 0:
        raise ValueError("steps must be >= 0")
    out = [bit & 1]
    b = bit & 1
    for _ in range(steps):
        b = next_background(rule, b)
        out.append(b)
    return out


def is_white_vacuum_stable(rule: int) -> bool:
    """True iff an all-white line stays white (rule bit 0 is clear)."""
    return rule_table(rule)[0] == 0


def is_black_vacuum_stable(rule: int) -> bool:
    """True iff an all-black line stays black (rule bit 7 is set)."""
    return rule_table(rule)[7] == 1
