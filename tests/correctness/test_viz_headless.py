# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

from puente_dynamics.viz import run_headless_selfcheck, spacetime_to_rgb


def test_viz_headless_selfcheck():
    run_headless_selfcheck()


def test_spacetime_scale():
    cells = [[0, 1], [1, 0]]
    rgb = spacetime_to_rgb(cells, scale=3, on=(1, 2, 3), off=(9, 9, 9))
    assert len(rgb) == 6
    assert len(rgb[0]) == 6
    assert rgb[0][0] == (9, 9, 9)
    assert rgb[0][3] == (1, 2, 3)
