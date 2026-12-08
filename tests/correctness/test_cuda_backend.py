# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""CUDA ↔ CPU identity tests (T1.21–T1.23, T1.43)."""

from __future__ import annotations

import numpy as np
import pytest

from puente_dynamics.cpu_bitpack import pack_row, step_packed_vectorized, unpack_row, words_for_width
from puente_dynamics.cpu_oracle import BoundaryMode, FixedBoundary, singleton_row
from puente_dynamics.cuda_backend import (
    cuda_available,
    evolve_cuda_batch,
    evolve_cuda_from_dense,
    step_cuda,
)

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def require_cuda():
    if not cuda_available():
        pytest.skip("CUDA/CuPy unavailable")


@pytest.mark.parametrize("width", [31, 32, 33, 63, 64, 65])
@pytest.mark.parametrize("rule", [0, 30, 90, 110, 150, 255])
def test_cuda_one_step_matches_cpu(require_cuda, width: int, rule: int) -> None:
    row = [((i * 7) ^ (i >> 2)) & 1 for i in range(width)]
    words = pack_row(row)
    gpu = unpack_row(step_cuda(rule, words, width), width)
    cpu = unpack_row(step_packed_vectorized(rule, words, width), width)
    assert gpu == cpu


@pytest.mark.parametrize("width", [32, 33, 64, 65])
def test_cuda_fixed_matches_cpu(require_cuda, width: int) -> None:
    row = [i % 2 for i in range(width)]
    fixed = FixedBoundary(1, 0)
    words = pack_row(row)
    gpu = unpack_row(
        step_cuda(30, words, width, mode=BoundaryMode.FIXED, fixed=fixed), width
    )
    cpu = unpack_row(
        step_packed_vectorized(30, words, width, mode=BoundaryMode.FIXED, fixed=fixed),
        width,
    )
    assert gpu == cpu


def test_cuda_evolve_matches_cpu(require_cuda) -> None:
    width = 65
    row = singleton_row(width)
    assert evolve_cuda_from_dense(30, row, 17) == unpack_row(
        __import__("puente_dynamics.cpu_bitpack", fromlist=["evolve_packed"]).evolve_packed(
            30, pack_row(row), width, 17
        ),
        width,
    )


def test_cuda_all_256_rules_width64(require_cuda) -> None:
    width = 64
    row = [((i * 5) + 2) % 2 for i in range(width)]
    words = pack_row(row)
    for rule in range(256):
        gpu = unpack_row(step_cuda(rule, words, width), width)
        cpu = unpack_row(step_packed_vectorized(rule, words, width), width)
        assert gpu == cpu


def test_cuda_batch_independent(require_cuda) -> None:
    width = 33
    nwords = words_for_width(width)
    batch = 8
    rows = []
    mats = np.zeros((batch, nwords), dtype=np.uint64)
    for b in range(batch):
        row = [((i + b) * 3) % 2 for i in range(width)]
        rows.append(row)
        mats[b] = pack_row(row)
    out = evolve_cuda_batch(90, mats, width, generations=5)
    from puente_dynamics.cpu_bitpack import evolve_packed

    for b in range(batch):
        expect = evolve_packed(90, mats[b], width, 5)
        assert np.array_equal(out[b], expect)
