# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Smoke tests for benchmark harness (does not assert absolute CUPSS)."""

from __future__ import annotations

from puente_dynamics.benchmarks.harness import (
    bench_cpu_bitpack,
    bench_expanding_cpu,
    bench_lightcone_fixed_proxy,
    time_call,
)


def test_time_call_warmup():
    n = {"i": 0}

    def fn():
        n["i"] += 1
        return n["i"]

    sec, result = time_call(fn, repeats=2, warmup=1)
    assert sec >= 0
    assert result >= 3


def test_cpu_bitpack_bench_sample():
    s = bench_cpu_bitpack(width=1024, generations=8, repeats=1)
    assert s.backend == "cpu_bitpack"
    assert s.cell_updates == 1024 * 8
    assert s.cups > 0


def test_expanding_and_proxy():
    a = bench_expanding_cpu(generations=32, repeats=1)
    assert a.name == "expanding_singleton"
    proxy = bench_lightcone_fixed_proxy(generations=32, backend="cpu", repeats=1)
    assert proxy and proxy[0].width == 1 + 2 * 32
