# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Guards + telemetry smoke (T1.54 / T1.55)."""

from __future__ import annotations

import pytest

from puente_dynamics.cpu_bitpack import pack_row
from puente_dynamics.cpu_oracle import singleton_row
from puente_dynamics.guards import CancelToken, CancelledError, MemoryCeilingError, MemoryGuards
from puente_dynamics.telemetry import nvml_snapshot


def test_memory_ceiling_host():
    g = MemoryGuards(max_host_bytes=16)
    with pytest.raises(MemoryCeilingError):
        g.check_host(32)


def test_cancel_token():
    tok = CancelToken()
    assert not tok.cancelled
    tok.cancel()
    with pytest.raises(CancelledError):
        tok.raise_if_cancelled()


@pytest.mark.cuda
def test_cuda_respects_memory_ceiling():
    from puente_dynamics.cuda_backend import cuda_available, evolve_cuda

    if not cuda_available():
        pytest.skip("CUDA unavailable")
    words = pack_row(singleton_row(256))
    with pytest.raises(MemoryCeilingError):
        evolve_cuda(
            30,
            words,
            256,
            1,
            memory_guards=MemoryGuards(max_device_bytes=8),
        )


def test_nvml_snapshot_does_not_raise():
    snap = nvml_snapshot()
    assert isinstance(snap.available, bool)
    d = snap.to_dict()
    assert "notes" in d
