# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Interactive lab session: start / pause / cancel wired to the engine (T1.61)."""

from __future__ import annotations

import enum
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from puente_dynamics.cpu_bitpack import evolve_packed_from_dense, step_packed, pack_row, unpack_row
from puente_dynamics.cpu_oracle import BoundaryMode, singleton_row, step_row
from puente_dynamics.guards import CancelToken, CancelledError


class LabState(str, enum.Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    FINISHED = "finished"


@dataclass
class LabConfig:
    rule: int = 30
    width: int = 127
    max_generations: int = 200
    boundary: BoundaryMode = BoundaryMode.PERIODIC
    backend: str = "cpu"  # cpu | cpu_oracle
    scale: int = 3
    steps_per_tick: int = 1
    tick_sleep_s: float = 0.0


@dataclass
class LabSession:
    """Cooperative evolve loop with pause/cancel.

    Headless-safe: drive with ``run_blocking`` or ``step_once``. The pygame
    window in ``run_pygame`` is optional.
    """

    config: LabConfig = field(default_factory=LabConfig)
    state: LabState = LabState.IDLE
    generation: int = 0
    history: list[list[int]] = field(default_factory=list)
    cancel: CancelToken = field(default_factory=CancelToken)
    _pause: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    on_update: Callable[["LabSession"], None] | None = None

    def __post_init__(self) -> None:
        if not self.history:
            self.reset_ic()

    @property
    def row(self) -> list[int]:
        return list(self.history[-1]) if self.history else []

    def reset_ic(self, row: Sequence[int] | None = None) -> None:
        with self._lock:
            ic = list(row) if row is not None else singleton_row(self.config.width)
            self.history = [ic]
            self.generation = 0
            self.state = LabState.IDLE
            self.cancel.reset()
            self._pause.clear()

    def start(self) -> None:
        with self._lock:
            if self.state is LabState.CANCELLED:
                self.cancel.reset()
            if self.generation >= self.config.max_generations:
                self.state = LabState.FINISHED
                return
            self.state = LabState.RUNNING
            self._pause.clear()

    def pause(self) -> None:
        with self._lock:
            if self.state is LabState.RUNNING:
                self.state = LabState.PAUSED
                self._pause.set()

    def resume(self) -> None:
        with self._lock:
            if self.state is LabState.PAUSED:
                self.state = LabState.RUNNING
                self._pause.clear()

    def request_cancel(self) -> None:
        self.cancel.cancel()
        self._pause.clear()
        with self._lock:
            self.state = LabState.CANCELLED

    def step_once(self) -> bool:
        """Advance one generation. Returns False if finished/cancelled/paused."""
        with self._lock:
            if self.state in (LabState.CANCELLED, LabState.FINISHED, LabState.IDLE, LabState.PAUSED):
                if self.state is LabState.PAUSED:
                    return False
                if self.state is LabState.IDLE:
                    return False
                return False
            if self.generation >= self.config.max_generations:
                self.state = LabState.FINISHED
                return False
            if self.cancel.cancelled:
                self.state = LabState.CANCELLED
                return False
            cfg = self.config
            cur = self.history[-1]
        try:
            self.cancel.raise_if_cancelled()
            if cfg.backend == "cpu_oracle":
                nxt = step_row(cfg.rule, cur, mode=cfg.boundary)
            elif cfg.backend == "cpu":
                words = pack_row(cur)
                words = step_packed(cfg.rule, words, len(cur), mode=cfg.boundary)
                nxt = unpack_row(words, len(cur))
            else:
                raise ValueError(f"lab backend {cfg.backend} not supported in interactive loop")
        except CancelledError:
            with self._lock:
                self.state = LabState.CANCELLED
            return False
        with self._lock:
            self.history.append(nxt)
            self.generation += 1
            if self.generation >= cfg.max_generations:
                self.state = LabState.FINISHED
                done = False
            else:
                done = True
        if self.on_update:
            self.on_update(self)
        return done

    def run_blocking(self, *, max_steps: int | None = None) -> LabState:
        """Run until finished, cancelled, or ``max_steps`` generations advanced."""
        self.start()
        advanced = 0
        while True:
            while self.state is LabState.PAUSED:
                if self.cancel.cancelled:
                    self.state = LabState.CANCELLED
                    return self.state
                time.sleep(0.01)
            if self.state is not LabState.RUNNING:
                return self.state
            if not self.step_once():
                return self.state
            advanced += 1
            if max_steps is not None and advanced >= max_steps:
                return self.state
            if self.config.tick_sleep_s > 0:
                time.sleep(self.config.tick_sleep_s)

    def run_generations_batch(self, n: int) -> list[int]:
        """Utility: evolve ``n`` steps from current row without changing pause UI."""
        cfg = self.config
        row = self.row
        if cfg.backend == "cpu_oracle":
            from puente_dynamics.cpu_oracle import evolve as evolve_oracle

            out = evolve_oracle(cfg.rule, row, n, mode=cfg.boundary)
            assert isinstance(out, list) and out and isinstance(out[0], int)
            return list(out)
        return evolve_packed_from_dense(cfg.rule, row, n, mode=cfg.boundary)


def run_pygame(session: LabSession | None = None) -> None:
    """Blocking pygame loop. Keys: Space=start/pause, C=cancel, R=reset, Esc=quit."""
    try:
        import pygame
    except ImportError as exc:  # pragma: no cover
        raise ImportError("install optional extra: pip install 'puente-dynamics[viz]'") from exc

    session = session or LabSession()
    cfg = session.config
    pygame.init()
    cell = max(1, cfg.scale)
    win_w = cfg.width * cell
    win_h = min(cfg.max_generations, 400) * cell + 28
    screen = pygame.display.set_mode((win_w, max(win_h, 120)))
    pygame.display.set_caption("Puente Dynamics Lab")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    scroll = 0

    running_ui = True
    while running_ui:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running_ui = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    session.request_cancel()
                    running_ui = False
                elif event.key == pygame.K_SPACE:
                    if session.state is LabState.RUNNING:
                        session.pause()
                    elif session.state in (LabState.PAUSED, LabState.IDLE, LabState.FINISHED):
                        if session.state is LabState.FINISHED:
                            session.reset_ic()
                        session.start()
                    elif session.state is LabState.CANCELLED:
                        session.reset_ic()
                        session.start()
                elif event.key == pygame.K_c:
                    session.request_cancel()
                elif event.key == pygame.K_r:
                    session.reset_ic()

        if session.state is LabState.RUNNING:
            for _ in range(max(1, cfg.steps_per_tick)):
                if not session.step_once():
                    break

        screen.fill((30, 30, 34))
        hist = session.history
        view_rows = (win_h - 28) // cell
        if len(hist) > view_rows:
            scroll = len(hist) - view_rows
        else:
            scroll = 0
        for yi, row in enumerate(hist[scroll : scroll + view_rows]):
            for x, bit in enumerate(row):
                color = (20, 20, 20) if bit else (235, 235, 235)
                pygame.draw.rect(screen, color, (x * cell, yi * cell, cell, cell))
        status = f"rule={cfg.rule} t={session.generation}/{cfg.max_generations} {session.state.value}  [Space] [C]ancel [R]eset"
        screen.blit(font.render(status, True, (200, 200, 200)), (6, win_h - 24))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


__all__ = ["LabConfig", "LabSession", "LabState", "run_pygame"]
