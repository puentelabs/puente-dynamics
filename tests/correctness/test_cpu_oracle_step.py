# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

from __future__ import annotations

from puente_dynamics.cpu_oracle import BoundaryMode, FixedBoundary, evolve, singleton_row, step_row


def test_rule90_periodic_singleton_xor() -> None:
    # Rule 90: left XOR right. Centered 1 on odd width.
    row = singleton_row(7)
    nxt = step_row(90, row, mode=BoundaryMode.PERIODIC)
    assert nxt == [0, 0, 1, 0, 1, 0, 0]


def test_fixed_white_boundaries() -> None:
    row = [1, 0, 0]
    nxt = step_row(30, row, mode=BoundaryMode.FIXED, fixed=FixedBoundary(0, 0))
    # neighborhoods: (0,1,0)->bit2 of 30=1; (1,0,0)->bit4=1; (0,0,0)->bit0=0
    assert nxt[0] == 1
    assert nxt[1] == 1
    assert nxt[2] == 0


def test_evolve_history_length() -> None:
    hist = evolve(30, singleton_row(15), 5, keep_history=True)
    assert len(hist) == 6
    assert hist[0] == singleton_row(15)
