# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Helpers to locate and cross-check the native C++ CPU baseline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def baseline_exe() -> Path | None:
    candidates = [
        ROOT / "build-cpu" / "Release" / "eca_cpu_baseline.exe",
        ROOT / "build-cpu" / "eca_cpu_baseline.exe",
    ]
    for c in candidates:
        if c.is_file():
            return c
    matches = list((ROOT / "build-cpu").rglob("eca_cpu_baseline.exe")) if (ROOT / "build-cpu").exists() else []
    return matches[0] if matches else None


def run_selfcheck() -> None:
    exe = baseline_exe()
    if exe is None:
        raise FileNotFoundError("eca_cpu_baseline.exe not built; run tools/build_cpu_baseline.ps1")
    subprocess.check_call([str(exe), "selfcheck"])


def bench_json(**kwargs) -> dict:
    exe = baseline_exe()
    if exe is None:
        raise FileNotFoundError("eca_cpu_baseline.exe not built; run tools/build_cpu_baseline.ps1")
    # CLI flags use --gens/--reps; accept generations as alias.
    key_map = {"generations": "gens", "generation": "gens"}
    args = [str(exe), "bench"]
    for k, v in kwargs.items():
        flag = key_map.get(k, k)
        args += [f"--{flag}", str(v)]
    out = subprocess.check_output(args, text=True)
    return json.loads(out.strip().splitlines()[-1])
