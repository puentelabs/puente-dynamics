# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Split-timing benchmark harness (task T1.50).

Reports phases separately: init, H2D, kernel, D2H, e2e. CUPSS uses the phase
named in each sample — never mix kernel-only and e2e into one speedup claim.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from puente_dynamics.cpu_bitpack import pack_row, unpack_row, words_for_width
from puente_dynamics.cpu_oracle import BoundaryMode, FixedBoundary, singleton_row
from puente_dynamics.native_cpu import baseline_exe, bench_json


@dataclass
class BenchSample:
    name: str
    backend: str
    phase: str  # init | h2d | kernel | d2h | e2e | native
    width: int
    generations: int
    batch: int
    seconds: float
    cell_updates: int
    cups: float
    notes: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        extras = d.pop("extras", {}) or {}
        d.update(extras)
        return d


@dataclass
class BenchSuite:
    samples: list[BenchSample] = field(default_factory=list)

    def add(self, sample: BenchSample) -> None:
        self.samples.append(sample)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps([s.to_dict() for s in self.samples], indent=indent) + "\n"


def time_call(fn: Callable[[], Any], *, repeats: int = 3, warmup: int = 1) -> tuple[float, Any]:
    """Return (best seconds, last result) after warmup."""
    result: Any = None
    for _ in range(warmup):
        result = fn()
    best = float("inf")
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return best, result


def _cups(cell_updates: int, seconds: float) -> float:
    if seconds <= 0:
        return float("inf")
    return cell_updates / seconds


def bench_cpu_bitpack(
    *,
    rule: int = 30,
    width: int = 1 << 20,
    generations: int = 64,
    repeats: int = 3,
) -> BenchSample:
    from puente_dynamics.cpu_bitpack import evolve_packed

    words = pack_row(singleton_row(width))
    cell_updates = width * generations

    def run():
        return evolve_packed(rule, words, width, generations, mode=BoundaryMode.PERIODIC)

    sec, _ = time_call(run, repeats=repeats, warmup=1)
    return BenchSample(
        name="fixed_width",
        backend="cpu_bitpack",
        phase="e2e",
        width=width,
        generations=generations,
        batch=1,
        seconds=sec,
        cell_updates=cell_updates,
        cups=_cups(cell_updates, sec),
        notes="host packed evolve; no device transfer",
    )


def bench_cpu_native(
    *,
    rule: int = 30,
    width: int = 1 << 20,
    generations: int = 64,
) -> BenchSample | None:
    if baseline_exe() is None:
        return None
    raw = bench_json(rule=rule, width=width, generations=generations)
    sec = float(raw["best_seconds"])
    cups = float(raw["cups"])
    return BenchSample(
        name="fixed_width",
        backend="cpu_native",
        phase="native",
        width=width,
        generations=generations,
        batch=1,
        seconds=sec,
        cell_updates=width * generations,
        cups=cups,
        notes="C++ eca_cpu_baseline",
        extras={"raw": raw},
    )


def bench_cuda_split(
    *,
    rule: int = 30,
    width: int = 1 << 20,
    generations: int = 64,
    repeats: int = 3,
) -> list[BenchSample]:
    """Split CuPy timings: H2D, kernel loop, D2H, and full e2e."""
    from puente_dynamics.cuda_backend import _mode_code, _module, cuda_available

    if not cuda_available():
        return []
    import cupy as cp

    from puente_dynamics.cuda_backend import evolve_cuda

    words = pack_row(singleton_row(width)).astype(np.uint64)
    nwords = words_for_width(width)
    cell_updates = width * generations
    fixed = FixedBoundary()
    mod = _module()
    kern = mod.get_function("eca_step_u64")
    block = 256
    grid = ((nwords + block - 1) // block,)
    args_tail = (
        np.int32(nwords),
        np.int32(width),
        np.int32(rule),
        np.int32(_mode_code(BoundaryMode.PERIODIC)),
        np.int32(fixed.left & 1),
        np.int32(fixed.right & 1),
    )

    # Warmup compile/launch.
    _ = evolve_cuda(rule, words, width, 1)

    def h2d():
        d = cp.asarray(words)
        cp.cuda.Stream.null.synchronize()
        return d

    sec_h2d, d_in = time_call(h2d, repeats=repeats, warmup=1)
    d_out = cp.empty_like(d_in)

    def kernel():
        cur, nxt = d_in, d_out
        for _ in range(generations):
            kern(grid, (block,), (cur, nxt) + args_tail)
            cur, nxt = nxt, cur
        cp.cuda.Stream.null.synchronize()
        return cur

    sec_k, d_final = time_call(kernel, repeats=repeats, warmup=1)

    def d2h():
        host = cp.asnumpy(d_final)
        cp.cuda.Stream.null.synchronize()
        return host

    sec_d2h, _ = time_call(d2h, repeats=repeats, warmup=1)

    def e2e():
        return evolve_cuda(rule, words, width, generations)

    sec_e2e, _ = time_call(e2e, repeats=repeats, warmup=1)

    common = dict(
        name="fixed_width",
        width=width,
        generations=generations,
        batch=1,
        cell_updates=cell_updates,
    )
    return [
        BenchSample(
            backend="cuda",
            phase="h2d",
            seconds=sec_h2d,
            cups=_cups(width, sec_h2d),
            notes="upload only; cups uses width as proxy bytes≠cells",
            **common,
        ),
        BenchSample(
            backend="cuda",
            phase="kernel",
            seconds=sec_k,
            cups=_cups(cell_updates, sec_k),
            notes="device ping-pong only; synchronized",
            **common,
        ),
        BenchSample(
            backend="cuda",
            phase="d2h",
            seconds=sec_d2h,
            cups=_cups(width, sec_d2h),
            notes="download final row only",
            **common,
        ),
        BenchSample(
            backend="cuda",
            phase="e2e",
            seconds=sec_e2e,
            cups=_cups(cell_updates, sec_e2e),
            notes="upload + kernel loop + download",
            **common,
        ),
    ]


def bench_expanding_cpu(
    *,
    rule: int = 30,
    generations: int = 512,
    repeats: int = 3,
) -> BenchSample:
    """Workload A (CPU): expanding singleton from width 1."""
    from puente_dynamics.cpu_oracle import ExpandingState, step_expanding

    def run():
        st = ExpandingState(row=[1], x0=0, background=0, generation=0)
        for _ in range(generations):
            st = step_expanding(rule, st)
        return st

    def count_updates() -> int:
        st = ExpandingState(row=[1], x0=0, background=0, generation=0)
        updates = 0
        for _ in range(generations):
            st = step_expanding(rule, st)
            updates += len(st.row)
        return updates

    updates = count_updates()
    sec, st = time_call(run, repeats=repeats, warmup=1)
    return BenchSample(
        name="expanding_singleton",
        backend="cpu_oracle",
        phase="e2e",
        width=len(st.row),
        generations=generations,
        batch=1,
        seconds=sec,
        cell_updates=updates,
        cups=_cups(updates, sec),
        notes="true expanding; CUDA M1 has no expanding kernel — see lightcone_fixed proxy",
    )


def bench_lightcone_fixed_proxy(
    *,
    rule: int = 30,
    generations: int = 512,
    backend: str = "cpu",
    repeats: int = 3,
) -> list[BenchSample]:
    """Workload A GPU proxy: fixed width W=1+2g, fixed-0 boundary, centered seed.

    Matches expanding white-vacuum support for radius-1 rules over `generations`
    steps when the window is exactly the light cone.
    """
    width = 1 + 2 * generations
    ic = singleton_row(width)
    cell_updates = width * generations
    samples: list[BenchSample] = []

    if backend in ("cpu", "both"):
        from puente_dynamics.cpu_bitpack import evolve_packed_from_dense

        def run_cpu():
            return evolve_packed_from_dense(
                rule,
                ic,
                generations,
                mode=BoundaryMode.FIXED,
                fixed=FixedBoundary(0, 0),
            )

        sec, _ = time_call(run_cpu, repeats=repeats, warmup=1)
        samples.append(
            BenchSample(
                name="lightcone_fixed_proxy",
                backend="cpu_bitpack",
                phase="e2e",
                width=width,
                generations=generations,
                batch=1,
                seconds=sec,
                cell_updates=cell_updates,
                cups=_cups(cell_updates, sec),
                notes="fixed W=1+2g vacuum ghosts; proxy for expanding singleton",
            )
        )

    if backend in ("cuda", "both"):
        from puente_dynamics.cuda_backend import cuda_available, evolve_cuda_from_dense

        if cuda_available():

            def run_cuda():
                return evolve_cuda_from_dense(
                    rule,
                    ic,
                    generations,
                    mode=BoundaryMode.FIXED,
                    fixed=FixedBoundary(0, 0),
                )

            sec, _ = time_call(run_cuda, repeats=repeats, warmup=1)
            samples.append(
                BenchSample(
                    name="lightcone_fixed_proxy",
                    backend="cuda",
                    phase="e2e",
                    width=width,
                    generations=generations,
                    batch=1,
                    seconds=sec,
                    cell_updates=cell_updates,
                    cups=_cups(cell_updates, sec),
                    notes="fixed W=1+2g vacuum ghosts; proxy for expanding singleton",
                )
            )
    return samples


def bench_batch_small(
    *,
    rule: int = 30,
    width: int = 64,
    batch: int = 1024,
    generations: int = 64,
    repeats: int = 3,
) -> list[BenchSample]:
    """Workload C: many small independent universes."""
    from puente_dynamics.cuda_backend import cuda_available, evolve_cuda_batch

    nwords = words_for_width(width)
    host = np.zeros((batch, nwords), dtype=np.uint64)
    for i in range(batch):
        host[i] = pack_row(singleton_row(width, center=i % width))
    cell_updates = width * generations * batch
    samples: list[BenchSample] = []

    # CPU serial baseline
    from puente_dynamics.cpu_bitpack import evolve_packed

    def run_cpu():
        out = np.empty_like(host)
        for i in range(batch):
            out[i] = evolve_packed(
                rule, host[i], width, generations, mode=BoundaryMode.PERIODIC
            )
        return out

    sec, _ = time_call(run_cpu, repeats=max(1, repeats // 2), warmup=1)
    samples.append(
        BenchSample(
            name="batch_small",
            backend="cpu_bitpack",
            phase="e2e",
            width=width,
            generations=generations,
            batch=batch,
            seconds=sec,
            cell_updates=cell_updates,
            cups=_cups(cell_updates, sec),
            notes="serial loop over batch",
        )
    )

    if cuda_available():
        def run_cuda():
            return evolve_cuda_batch(rule, host, width, generations)

        sec, _ = time_call(run_cuda, repeats=repeats, warmup=1)
        samples.append(
            BenchSample(
                name="batch_small",
                backend="cuda",
                phase="e2e",
                width=width,
                generations=generations,
                batch=batch,
                seconds=sec,
                cell_updates=cell_updates,
                cups=_cups(cell_updates, sec),
                notes="batched grid.y kernel",
            )
        )
    return samples


def run_milestone1_smoke(
    *,
    short: bool = True,
) -> BenchSuite:
    """Short controlled suite for T1.50–T1.53. Does not claim product speedups."""
    suite = BenchSuite()
    if short:
        w, g, batch, gens_exp = 1 << 16, 32, 256, 128
    else:
        w, g, batch, gens_exp = 1 << 20, 64, 1024, 512

    suite.add(bench_cpu_bitpack(width=w, generations=g))
    native = bench_cpu_native(width=w, generations=g)
    if native:
        suite.add(native)
    for s in bench_cuda_split(width=w, generations=g):
        suite.add(s)
    suite.add(bench_expanding_cpu(generations=gens_exp))
    for s in bench_lightcone_fixed_proxy(generations=gens_exp, backend="both"):
        suite.add(s)
    for s in bench_batch_small(batch=batch, generations=g):
        suite.add(s)
    return suite


# silence unused import warning for unpack_row in static checkers
_ = unpack_row

__all__ = [
    "BenchSample",
    "BenchSuite",
    "bench_batch_small",
    "bench_cpu_bitpack",
    "bench_cpu_native",
    "bench_cuda_split",
    "bench_expanding_cpu",
    "bench_lightcone_fixed_proxy",
    "run_milestone1_smoke",
    "time_call",
]
