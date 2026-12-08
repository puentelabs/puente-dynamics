# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Perturbation parity CPU vs CUDA (task T1.44)."""

from __future__ import annotations

import pytest

from puente_dynamics.cpu_oracle import singleton_row
from puente_dynamics.perturbation import evolve_pair, flip_site


@pytest.mark.cuda
def test_perturbation_parity_cpu_cuda():
    from puente_dynamics.cuda_backend import cuda_available

    if not cuda_available():
        pytest.skip("CUDA unavailable")
    ic = singleton_row(64)
    pert = flip_site(ic, 7)
    cpu = evolve_pair(30, ic, pert, 32, backend="cpu")
    gpu = evolve_pair(30, ic, pert, 32, backend="cuda")
    assert cpu.hamming == gpu.hamming
    assert cpu.xor_row == gpu.xor_row
