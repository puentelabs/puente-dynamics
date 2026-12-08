# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Perturbation helpers and Hamming/XOR measurements (task T1.34).

All outputs are labeled measurements, not certificates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from puente_dynamics.cpu_oracle import BoundaryMode, FixedBoundary, evolve as evolve_oracle
from puente_dynamics.cpu_bitpack import evolve_packed_from_dense


@dataclass(frozen=True)
class DiffReport:
    """Measurement: bitwise disagreement between two equal-length rows."""

    hamming: int
    xor_row: list[int]
    width: int
    label: str = "measurement"


def xor_rows(a: Sequence[int], b: Sequence[int]) -> list[int]:
    if len(a) != len(b):
        raise ValueError("row lengths must match")
    return [(x ^ y) & 1 for x, y in zip(a, b)]


def hamming(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(xor_rows(a, b))


def flip_site(row: Sequence[int], x: int) -> list[int]:
    out = [b & 1 for b in row]
    if not 0 <= x < len(out):
        raise IndexError("site out of range")
    out[x] ^= 1
    return out


def diff_rows(a: Sequence[int], b: Sequence[int]) -> DiffReport:
    xr = xor_rows(a, b)
    return DiffReport(hamming=sum(xr), xor_row=xr, width=len(xr))


def evolve_pair(
    rule: int,
    base: Sequence[int],
    perturbed: Sequence[int],
    generations: int,
    *,
    backend: str = "cpu",
    mode: BoundaryMode = BoundaryMode.PERIODIC,
    fixed: FixedBoundary | None = None,
) -> DiffReport:
    """Evolve two ICs and return final-row Hamming/XOR (measurement)."""
    if backend == "cpu_oracle":
        a = evolve_oracle(rule, base, generations, mode=mode, fixed=fixed)
        b = evolve_oracle(rule, perturbed, generations, mode=mode, fixed=fixed)
        assert isinstance(a, list) and isinstance(b, list) and a and isinstance(a[0], int)
    elif backend == "cpu":
        a = evolve_packed_from_dense(rule, base, generations, mode=mode, fixed=fixed)
        b = evolve_packed_from_dense(rule, perturbed, generations, mode=mode, fixed=fixed)
    elif backend == "cuda":
        from puente_dynamics.cuda_backend import evolve_cuda_from_dense

        a = evolve_cuda_from_dense(rule, base, generations, mode=mode, fixed=fixed)
        b = evolve_cuda_from_dense(rule, perturbed, generations, mode=mode, fixed=fixed)
    else:
        raise ValueError(f"unknown backend {backend}")
    return diff_rows(a, b)  # type: ignore[arg-type]


__all__ = [
    "DiffReport",
    "diff_rows",
    "evolve_pair",
    "flip_site",
    "hamming",
    "xor_rows",
]
