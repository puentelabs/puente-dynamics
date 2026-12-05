# Milestone 1 report — Puente Dynamics

**Date:** 2026-12-04  
**Host:** reference-host (RTX 4090, see `docs/ENVIRONMENT.md`)  
**Evidence:** `artifacts/m1_bench_full.json` (regenerate with `python -m puente_dynamics bench --full`)  
**Status:** EMPIRICAL OBSERVATION — numbers below are measured on this machine; not product guarantees.

## What shipped

| Lane | Delivered |
|---|---|
| CPU oracle | All 256 ECA rules; periodic/fixed/driven/expanding; background evolution |
| CPU bitpack | `uint64` LSB packing; vectorized step; matches oracle |
| C++ baseline | `eca_cpu_baseline` for fair CUPSS |
| CUDA | CuPy RawModule/NVRTC; ping-pong; batched `grid.y`; CPU↔CUDA identity tests |
| API/CLI | `engine.evolve`, extractors, manifest, perturbation (measurement), checkpoints, `evolve`/`dump`/`compare`/`bench` |
| Bench | Split H2D / kernel / D2H / e2e; workloads A–C |
| Telemetry/guards | Read-only NVML/CuPy snapshot; cancel token + host/device ceilings |

Headless viz + interactive `LabSession` (`T1.60`/`T1.61`) landed. SPDX/third-party stubs and draft CPU CI (`T0.5`/`T0.6`) landed. License / remote / power-ladder apply remain **owner-only** (`T1.91`).

## Correctness

- 283 pytest tests green on the development venv (includes CUDA markers when device present).
- All-256 rule identity CPU↔CUDA at width 64; width battery includes CUDA paths.
- Perturbation Hamming/XOR parity CPU↔CUDA (`T1.44`).
- Checkpoint restart equality (JSON + binary sidecar).

## Measured CUPSS (rule 30, best-of short reps)

Phases must not be compared as a single “speedup.” Kernel ≠ e2e.

### Workload B — large fixed width (`W=2^20`, `G=64`)

| Backend | Phase | CUPSS |
|---|---|---|
| cpu_bitpack | e2e | ~2.17e9 |
| cpu_native (C++) | native | ~5.11e9 |
| cuda | kernel | ~6.69e10 |
| cuda | e2e (H2D+kernel+D2H) | ~5.82e10 |

Rough ratios on this run: CUDA kernel ≈ 13× C++ baseline; CUDA e2e ≈ 11× C++. Small widths (e.g. 65k) are launch-bound and can lose to CPU — do not quote those as GPU wins.

### Workload A — expanding singleton

| Backend | Notes | CUPSS |
|---|---|---|
| cpu_oracle expanding `G=512` | true expanding | ~1.8e6 |
| cpu_bitpack light-cone proxy `W=1+2G` | fixed vacuum ghosts | ~5.3e7 |
| cuda light-cone proxy | same proxy | ~8.2e7 |

CUDA M1 has no native expanding kernel; proxy uses fixed width equal to the light cone.

### Workload C — many small universes (`W=64`, `G=64`, `batch=1024`)

| Backend | CUPSS |
|---|---|
| cpu_bitpack (serial loop) | ~3.0e6 |
| cuda batched | ~3.4e9 |

Batching is where the M1 GPU path pays off most clearly (~1000× vs serial Python bitpack loop on this sample).

## Bottlenecks / ROI proposals

1. **Launch overhead** dominates narrow single-universe runs → prefer batched ICs or fuse generations (M2: temporal blocking / CUDA Graphs).
2. **Expanding mode** still host-side → device expanding or grow-in-place buffer is high ROI for Workload A.
3. **C++ CPU** already ~2× NumPy bitpack; keep it as the fair host baseline.
4. **Observers on device** (Hamming/XOR reduce) would cut D2H for analysis workloads (M2 `T2.3`).
5. **Power ladder / joules** deferred until owner authorizes NVML power-limit changes (`T2.10`).

## Explicit non-claims

- No public release, LICENSE, or remote push without owner go-ahead.
- No power-limit / clock changes performed.
- Bench numbers are not formal certificates and are not Rule 30 Prize results.
