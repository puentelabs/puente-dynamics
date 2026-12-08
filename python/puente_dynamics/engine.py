# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Backend-agnostic Engine protocol (task T1.30)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from puente_dynamics.cpu_bitpack import evolve_packed_from_dense
from puente_dynamics.cpu_oracle import BoundaryMode, FixedBoundary

BackendName = Literal["cpu", "cpu_oracle", "cuda"]


@dataclass(frozen=True)
class EvolveResult:
    row: list[int]
    rule: int
    generations: int
    backend: str
    mode: str


def evolve(
    rule: int,
    initial: Sequence[int],
    generations: int,
    *,
    backend: BackendName = "cpu",
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
) -> EvolveResult:
    """Evolve using the selected backend.

    - ``cpu``: bit-packed NumPy/C-equivalent path
    - ``cpu_oracle``: dense pure-Python oracle
    - ``cuda``: CuPy device ping-pong (periodic/fixed only)
    """
    if backend == "cpu_oracle":
        from puente_dynamics.cpu_oracle import evolve as evolve_oracle

        row = evolve_oracle(
            rule, initial, generations, mode=mode, fixed=fixed
        )
        if not isinstance(row, list) or (row and isinstance(row[0], list)):
            raise TypeError("cpu_oracle evolve returned unexpected type for fixed-width mode")
        out = row  # type: ignore[assignment]
    elif backend == "cpu":
        out = evolve_packed_from_dense(
            rule, initial, generations, mode=mode, fixed=fixed
        )
    elif backend == "cuda":
        from puente_dynamics.cuda_backend import evolve_cuda_from_dense

        out = evolve_cuda_from_dense(
            rule, initial, generations, mode=mode, fixed=fixed
        )
    else:
        raise ValueError(f"unknown backend {backend}")
    return EvolveResult(
        row=list(out),
        rule=rule,
        generations=generations,
        backend=backend,
        mode=mode.value,
    )
