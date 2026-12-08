# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Compare C++ baseline evolve output to Python bitpack oracle (task T1.14)."""

from __future__ import annotations

import subprocess

import pytest

from puente_dynamics.cpu_bitpack import evolve_packed_from_dense
from puente_dynamics.cpu_oracle import BoundaryMode, singleton_row
from puente_dynamics.native_cpu import baseline_exe


@pytest.fixture(scope="module")
def exe():
    path = baseline_exe()
    if path is None:
        pytest.skip("native CPU baseline not built (run tools/build_cpu_baseline.ps1)")
    return path


def test_native_selfcheck(exe) -> None:
    subprocess.check_call([str(exe), "selfcheck"])


@pytest.mark.parametrize("width", [31, 32, 33, 63, 64, 65])
@pytest.mark.parametrize("gens", [0, 1, 17])
def test_native_evolve_matches_python(exe, width: int, gens: int) -> None:
    out = subprocess.check_output(
        [
            str(exe),
            "evolve",
            "--rule",
            "30",
            "--width",
            str(width),
            "--gens",
            str(gens),
        ],
        text=True,
    ).strip()
    # CLI prints '#' / '.'
    got = [1 if c == "#" else 0 for c in out]
    expect = evolve_packed_from_dense(30, singleton_row(width), gens, mode=BoundaryMode.PERIODIC)
    assert got == expect
