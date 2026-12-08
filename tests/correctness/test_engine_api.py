# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Engine / extractors / manifest / perturbation / checkpoint (T1.30–T1.35)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from puente_dynamics.checkpoint import load_checkpoint, save_checkpoint
from puente_dynamics.cpu_oracle import BoundaryMode, singleton_row
from puente_dynamics.engine import evolve
from puente_dynamics.extractors import (
    extract_column,
    extract_diagonal,
    extract_region,
    extract_row,
    record_spacetime,
)
from puente_dynamics.manifest import ic_hash, make_manifest
from puente_dynamics.perturbation import diff_rows, evolve_pair, flip_site, hamming


def test_engine_cpu_matches_oracle():
    ic = singleton_row(63)
    a = evolve(30, ic, 20, backend="cpu")
    b = evolve(30, ic, 20, backend="cpu_oracle")
    assert a.row == b.row


def test_extractors_row_col_diag_region():
    ic = singleton_row(31)
    st = record_spacetime(90, ic, 10, mode=BoundaryMode.PERIODIC)
    assert not isinstance(st, list)
    assert extract_row(st, 0) == ic
    col = extract_column(st, 15)
    assert len(col) == 11
    diag = extract_diagonal(st, x_start=15, t_start=0, slope=1, length=5)
    assert len(diag) == 5
    region = extract_region(st, t0=0, t1=3, x0=10, x1=20)
    assert len(region) == 3 and len(region[0]) == 10


def test_manifest_roundtrip(tmp_path: Path):
    ic = singleton_row(16)
    m = make_manifest(
        rule=30,
        generations=8,
        backend="cpu",
        boundary="periodic",
        initial=ic,
    )
    path = m.write(tmp_path / "exp.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["rule"] == 30
    assert data["pack"] == "uint64-lsb0"
    assert data["seed"]["ic_hash"] == ic_hash(ic)


def test_perturbation_flip_increases_hamming():
    ic = singleton_row(32)
    pert = flip_site(ic, 4)
    assert hamming(ic, pert) == 1
    report = evolve_pair(30, ic, pert, 16, backend="cpu")
    assert report.hamming >= 1
    assert report.label == "measurement"


def test_checkpoint_restart_equality(tmp_path: Path):
    ic = singleton_row(64)
    mid = evolve(30, ic, 10, backend="cpu").row
    path = tmp_path / "cp.json"
    save_checkpoint(path, rule=30, row=mid, generation=10, boundary=BoundaryMode.PERIODIC)
    loaded = load_checkpoint(path)
    assert loaded.row_bits == mid
    cont_a = evolve(30, mid, 10, backend="cpu").row
    cont_b = evolve(30, loaded.row_bits, 10, backend="cpu").row
    assert cont_a == cont_b
    assert diff_rows(cont_a, evolve(30, ic, 20, backend="cpu").row).hamming == 0


def test_checkpoint_binary(tmp_path: Path):
    ic = singleton_row(65)
    path = tmp_path / "cp.bin"
    save_checkpoint(path, rule=110, row=ic, generation=0, binary=True)
    loaded = load_checkpoint(path)
    assert loaded.row_bits == ic
    assert loaded.rule == 110


@pytest.mark.cuda
def test_engine_cuda_matches_cpu():
    from puente_dynamics.cuda_backend import cuda_available

    if not cuda_available():
        pytest.skip("CUDA unavailable")
    ic = singleton_row(64)
    a = evolve(30, ic, 40, backend="cpu")
    b = evolve(30, ic, 40, backend="cuda")
    assert a.row == b.row
