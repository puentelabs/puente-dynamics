# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

from __future__ import annotations

from puente_dynamics.background import (
    background_orbit,
    is_white_vacuum_stable,
    next_background,
)
from puente_dynamics.cpu_bitpack import evolve_expanding_packed, evolve_packed_from_dense
from puente_dynamics.cpu_oracle import (
    BoundaryMode,
    ExpandingState,
    alternating_driver,
    evolve,
    singleton_row,
    step_expanding,
    step_row,
)


def test_next_background_white_stable_for_rule30() -> None:
    assert next_background(30, 0) == 0
    assert is_white_vacuum_stable(30)
    assert not is_white_vacuum_stable(1)
    # Rule 1: 000→1 and 111→0, so uniform field oscillates.
    assert background_orbit(1, 0, 3) == [0, 1, 0, 1]


def test_expanding_singleton_rule30_matches_light_cone() -> None:
    # Width grows by 2 each generation; vacuum stable.
    state = ExpandingState(row=[1], x0=0, background=0, generation=0)
    for t in range(1, 8):
        state = step_expanding(30, state)
        assert state.generation == t
        assert state.x0 == -t
        assert len(state.row) == 1 + 2 * t
        assert state.background == 0
        assert sum(state.row) >= 1


def test_expanding_matches_fixed_window_interior() -> None:
    # Evolve expanding singleton; compare interior against a large fixed white canvas.
    gens = 10
    seed = [1]
    exp = evolve(30, seed, gens, mode=BoundaryMode.EXPANDING, x0=0, background=0)
    assert isinstance(exp, ExpandingState)
    # Large enough white canvas with the seed at the same absolute origin.
    width = 1 + 2 * gens + 4
    canvas = [0] * width
    origin = gens + 2
    canvas[origin] = 1
    fixed = evolve(30, canvas, gens, mode=BoundaryMode.FIXED)
    # Map expanding window into canvas coordinates.
    for i, bit in enumerate(exp.row):
        assert fixed[origin + exp.x0 + i] == bit


def test_expanding_odd_rule_background_flips() -> None:
    # Rule 1: 000 → 1, so white vacuum becomes black immediately.
    state = evolve(1, [0, 0, 0], 1, mode=BoundaryMode.EXPANDING, background=0)
    assert isinstance(state, ExpandingState)
    assert state.background == 1
    assert len(state.row) == 5  # 3 + 2
    assert all(b == 1 for b in state.row)


def test_driven_alternating_boundary() -> None:
    driver = alternating_driver(period=2, phase=0)
    row = [0, 0, 0, 0, 0]
    # t=0 ghosts are 1; neighborhood at ends sees driver bits.
    nxt = step_row(90, row, mode=BoundaryMode.DRIVEN, driver=driver, generation=0)
    # Rule 90: left XOR right. All zeros with left ghost 1, right ghost 1:
    # x0: 1 XOR 0 = 1; x4: 0 XOR 1 = 1; middle 0.
    assert nxt[0] == 1
    assert nxt[-1] == 1
    assert nxt[1:-1] == [0, 0, 0]


def test_packed_driven_and_expanding_wrappers() -> None:
    driver = alternating_driver(2)
    dense = evolve_packed_from_dense(
        90,
        [0] * 16,
        3,
        mode=BoundaryMode.DRIVEN,
        driver=driver,
        vectorized=False,
    )
    assert dense == evolve(90, [0] * 16, 3, mode=BoundaryMode.DRIVEN, driver=driver)

    exp = evolve_expanding_packed(30, [1], 5, x0=0, background=0)
    ref = evolve(30, [1], 5, mode=BoundaryMode.EXPANDING)
    assert isinstance(ref, ExpandingState)
    assert exp.row == ref.row
    assert exp.x0 == ref.x0
    assert exp.background == ref.background
