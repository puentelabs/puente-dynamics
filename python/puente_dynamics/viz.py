# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Minimal exact-cell spacetime viewer (task T1.60). Optional ``[viz]`` extra."""

from __future__ import annotations

from typing import Sequence

from puente_dynamics.cpu_oracle import BoundaryMode, evolve, singleton_row
from puente_dynamics.extractors import Spacetime, record_spacetime


def spacetime_to_rgb(
    cells: Sequence[Sequence[int]],
    *,
    on=(0, 0, 0),
    off=(255, 255, 255),
    scale: int = 1,
) -> list[list[tuple[int, int, int]]]:
    """Nearest-neighbor scale a 0/1 grid to RGB (time downward)."""
    if scale < 1:
        raise ValueError("scale must be >= 1")
    out: list[list[tuple[int, int, int]]] = []
    for row in cells:
        pix = [on if (b & 1) else off for b in row]
        wide = [c for c in pix for _ in range(scale)]
        for _ in range(scale):
            out.append(list(wide))
    return out


def render_singleton_png(
    path: str,
    *,
    rule: int = 30,
    width: int = 63,
    generations: int = 32,
    scale: int = 4,
) -> str:
    """Write a PNG via pygame; requires optional ``pygame`` dependency."""
    try:
        import pygame
    except ImportError as exc:  # pragma: no cover
        raise ImportError("install optional extra: pip install 'puente-dynamics[viz]'") from exc

    st = record_spacetime(
        rule,
        singleton_row(width),
        generations,
        mode=BoundaryMode.PERIODIC,
    )
    assert isinstance(st, Spacetime)
    rgb = spacetime_to_rgb(st.cells, scale=scale)
    h, w = len(rgb), len(rgb[0])
    surf = pygame.Surface((w, h))
    px = pygame.PixelArray(surf)
    for y, row in enumerate(rgb):
        for x, color in enumerate(row):
            px[x, y] = surf.map_rgb(color)
    del px
    pygame.image.save(surf, path)
    return path


def run_headless_selfcheck() -> None:
    """No display required: build a small RGB buffer and optionally skip PNG."""
    hist = evolve(90, singleton_row(15), 5, mode=BoundaryMode.PERIODIC, keep_history=True)
    assert isinstance(hist, list)
    rgb = spacetime_to_rgb(hist, scale=2)  # type: ignore[arg-type]
    assert len(rgb) == 6 * 2
    assert len(rgb[0]) == 15 * 2


__all__ = ["render_singleton_png", "run_headless_selfcheck", "spacetime_to_rgb"]
