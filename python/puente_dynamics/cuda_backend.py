# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""CuPy RawModule CUDA backend for bit-packed elementary CA (tasks T1.20–T1.23)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from puente_dynamics.cpu_bitpack import pack_row, unpack_row, words_for_width
from puente_dynamics.cpu_oracle import BoundaryMode, FixedBoundary

_CUDA_SRC = Path(__file__).resolve().parents[2] / "src" / "cuda" / "eca_step.cu"


class CudaUnavailableError(RuntimeError):
    pass


def cuda_available() -> bool:
    try:
        import cupy as cp  # noqa: F401

        cp.cuda.runtime.getDeviceCount()
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _module():
    if not cuda_available():
        raise CudaUnavailableError("CuPy/CUDA device not available")
    import cupy as cp

    source = _CUDA_SRC.read_text(encoding="utf-8")
    # NVRTC via code= (path= alone failed with "need CUDA C++ code" on CuPy 14).
    return cp.RawModule(
        code=source,
        name_expressions=("eca_step_u64", "eca_step_u64_batched"),
        backend="nvrtc",
    )


def _mode_code(mode: BoundaryMode) -> int:
    if mode is BoundaryMode.PERIODIC:
        return 0
    if mode is BoundaryMode.FIXED:
        return 1
    raise ValueError(f"CUDA M1 backend supports periodic/fixed only, got {mode}")


def step_cuda(
    rule: int,
    words: np.ndarray,
    width: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
) -> np.ndarray:
    """One generation on host uint64 words via GPU; returns host uint64 array."""
    import cupy as cp

    if words.dtype != np.uint64:
        words = words.astype(np.uint64, copy=False)
    nwords = words_for_width(width)
    if words.size != nwords:
        raise ValueError(f"expected {nwords} words for width {width}, got {words.size}")
    fixed = fixed or FixedBoundary()
    mod = _module()
    kern = mod.get_function("eca_step_u64")

    d_in = cp.asarray(words)
    d_out = cp.empty_like(d_in)
    block = 256
    grid = ((nwords + block - 1) // block,)
    kern(
        grid,
        (block,),
        (
            d_in,
            d_out,
            np.int32(nwords),
            np.int32(width),
            np.int32(rule),
            np.int32(_mode_code(mode)),
            np.int32(fixed.left & 1),
            np.int32(fixed.right & 1),
        ),
    )
    return cp.asnumpy(d_out)


def evolve_cuda(
    rule: int,
    words: np.ndarray,
    width: int,
    generations: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
    cancel=None,
    memory_guards=None,
) -> np.ndarray:
    """Evolve on device with ping-pong buffers; download final row only."""
    import cupy as cp

    from puente_dynamics.guards import MemoryGuards, words_nbytes

    if generations < 0:
        raise ValueError("generations must be >= 0")
    if generations == 0:
        return np.array(words, dtype=np.uint64, copy=True)

    if words.dtype != np.uint64:
        words = words.astype(np.uint64, copy=False)
    nwords = words_for_width(width)
    if words.size != nwords:
        raise ValueError(f"expected {nwords} words for width {width}, got {words.size}")
    guards = memory_guards or MemoryGuards()
    host_bytes = words_nbytes(nwords)
    guards.check_host(host_bytes)
    guards.check_device(host_bytes * 2)  # ping-pong pair
    fixed = fixed or FixedBoundary()
    mod = _module()
    kern = mod.get_function("eca_step_u64")

    d_a = cp.asarray(words)
    d_b = cp.empty_like(d_a)
    block = 256
    grid = ((nwords + block - 1) // block,)
    args_tail = (
        np.int32(nwords),
        np.int32(width),
        np.int32(rule),
        np.int32(_mode_code(mode)),
        np.int32(fixed.left & 1),
        np.int32(fixed.right & 1),
    )
    cur, nxt = d_a, d_b
    for gen in range(generations):
        if cancel is not None:
            cancel.raise_if_cancelled()
        kern(grid, (block,), (cur, nxt) + args_tail)
        cur, nxt = nxt, cur
        # cooperative check cadence for long runs
        if cancel is not None and (gen & 63) == 63:
            cp.cuda.Stream.null.synchronize()
            cancel.raise_if_cancelled()
    return cp.asnumpy(cur)


def evolve_cuda_from_dense(
    rule: int,
    initial: Sequence[int],
    generations: int,
    **kwargs,
) -> list[int]:
    width = len(initial)
    words = pack_row(initial)
    final = evolve_cuda(rule, words, width, generations, **kwargs)
    return unpack_row(final, width)


def evolve_cuda_batch(
    rule: int,
    batch_words: np.ndarray,
    width: int,
    generations: int,
    *,
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
) -> np.ndarray:
    """Evolve a batch of independent universes.

    `batch_words` shape: (batch, nwords) uint64.
    """
    import cupy as cp

    if batch_words.ndim != 2 or batch_words.dtype != np.uint64:
        raise ValueError("batch_words must be 2-D uint64 (batch, nwords)")
    batch, nwords = batch_words.shape
    if nwords != words_for_width(width):
        raise ValueError("nwords mismatch for width")
    if generations < 0:
        raise ValueError("generations must be >= 0")
    if generations == 0:
        return batch_words.copy()

    fixed = fixed or FixedBoundary()
    mod = _module()
    kern = mod.get_function("eca_step_u64_batched")
    d_a = cp.asarray(batch_words)
    d_b = cp.empty_like(d_a)
    block = 256
    grid = ((nwords + block - 1) // block, batch)
    args_tail = (
        np.int32(nwords),
        np.int32(width),
        np.int32(rule),
        np.int32(_mode_code(mode)),
        np.int32(fixed.left & 1),
        np.int32(fixed.right & 1),
        np.int32(batch),
    )
    cur, nxt = d_a, d_b
    for _ in range(generations):
        kern(grid, (block,), (cur, nxt) + args_tail)
        cur, nxt = nxt, cur
    return cp.asnumpy(cur)


__all__ = [
    "CudaUnavailableError",
    "cuda_available",
    "evolve_cuda",
    "evolve_cuda_batch",
    "evolve_cuda_from_dense",
    "step_cuda",
]
