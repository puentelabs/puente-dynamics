# Native CPU baseline (task T1.14)

Bit-packed `uint64` elementary CA step in C++17, matching
`puente_dynamics.cpu_bitpack.step_packed_vectorized` / `docs/COORDINATES.md`.

## Build (Windows / MSVC)

From the repo root:

```powershell
powershell -File tools/build_cpu_baseline.ps1
```

Artifacts land under `build-cpu/` (gitignored). Binary: `eca_cpu_baseline.exe`.

## CLI

```text
eca_cpu_baseline selfcheck
eca_cpu_baseline evolve --rule 30 --width 65 --gens 20
eca_cpu_baseline bench  --rule 30 --width 1048576 --gens 64 --reps 3
```

`bench` prints JSON with `cups` (cell updates per second) using **executed**
`width * gens` updates (best of `--reps`).

## Correctness

Python remains the semantic authority. Pytest module
`tests/correctness/test_native_cpu_baseline.py` compares CLI evolve strings to
the Python packed path when the binary is present.
