# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""LabSession start/pause/cancel (T1.61)."""

from __future__ import annotations

import threading
import time

from puente_dynamics.lab import LabConfig, LabSession, LabState


def test_run_blocking_finishes():
    lab = LabSession(LabConfig(width=31, max_generations=10, backend="cpu"))
    assert lab.run_blocking() is LabState.FINISHED
    assert lab.generation == 10
    assert len(lab.history) == 11


def test_pause_and_resume():
    lab = LabSession(
        LabConfig(width=31, max_generations=40, backend="cpu", tick_sleep_s=0.01)
    )

    def runner():
        lab.run_blocking()

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    # Wait until some progress, then pause.
    deadline = time.time() + 2.0
    while lab.generation < 3 and time.time() < deadline:
        time.sleep(0.005)
    lab.pause()
    deadline = time.time() + 1.0
    while lab.state is not LabState.PAUSED and time.time() < deadline:
        time.sleep(0.005)
    assert lab.state is LabState.PAUSED
    paused_at = lab.generation
    time.sleep(0.05)
    assert lab.generation == paused_at
    lab.resume()
    t.join(timeout=5.0)
    assert lab.state is LabState.FINISHED
    assert lab.generation == 40


def test_cancel_stops():
    lab = LabSession(LabConfig(width=63, max_generations=10_000, backend="cpu"))

    def runner():
        lab.run_blocking()

    t = threading.Thread(target=runner)
    t.start()
    time.sleep(0.01)
    lab.request_cancel()
    t.join(timeout=2.0)
    assert lab.state is LabState.CANCELLED
    assert lab.generation < 10_000


def test_reset_after_cancel():
    lab = LabSession(LabConfig(width=15, max_generations=5, backend="cpu_oracle"))
    lab.request_cancel()
    lab.reset_ic()
    assert lab.state is LabState.IDLE
    assert lab.generation == 0
    assert lab.run_blocking() is LabState.FINISHED
