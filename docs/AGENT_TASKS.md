# Agent task board

**How to claim:** change `Status` from `open` → `claimed`, set `Owner` and `Claimed` (UTC).  
**How to finish:** `Status` → `done`, add `Done` commit SHA / PR, fill `Notes`.  
**Blocked:** `Status` → `blocked` and say why. Do not claim a task whose `Depends` are not all `done`.

Statuses: `open` · `claimed` · `blocked` · `done` · `cancelled`

Coordinates with [`FEATURES.md`](FEATURES.md) and [`AGENTS.md`](../AGENTS.md).

---

## Milestone 0 — Bootstrap (repo hygiene)

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T0.1 | Create isolated repo layout, `.gitignore`, README, `pyproject.toml` | F0.1 | — | done | Grok | 2026-12-03 | bootstrap | Outside Rule30 trees |
| T0.2 | Write FEATURES + AGENT_TASKS + AGENTS coordination docs | F0.2 | T0.1 | done | Grok | 2026-12-03 | bootstrap | This board |
| T0.3 | Record reference-host environment snapshot | F0.5 | T0.1 | done | Grok | 2026-12-03 | bootstrap | `docs/ENVIRONMENT.md` |
| T0.4 | Create dedicated local venv/conda env; document activate steps | F0.5 | T0.3 | done | Grok | 2026-12-03 | bootstrap | `.venv` local; activate `.\\.venv\\Scripts\\activate` |
| T0.5 | Add SPDX/header policy stub + third-party research notes skeleton | F0.3 | T0.2 | done | Grok | 2026-12-05 | — | `docs/SPDX_POLICY.md` + `docs/third_party/` |
| T0.6 | Draft GitHub Actions CPU CI workflow (disabled until remote) | F0.4 | T0.4 | done | Grok | 2026-12-05 | — | `.github/workflows/ci-cpu.yml` workflow_dispatch only |

---

## Milestone 1 — Working engine + correctness + first numbers

### Prior art & design

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.1 | Write short prior-art note: CAE, bit-packing, temporal blocking, CuPy RawKernel, LOP3, CellPyLib, Taichi | F2.1 | T0.2 | done | Grok | 2026-12-03T05:23:00Z | — | `docs/prior_art.md` |
| T1.2 | Document Wolfram rule numbering ↔ Boolean LUT ↔ PTX `lop3.b32` immLut mapping with tests | F2.2 | T1.1 | done | Grok | 2026-12-03T05:23:00Z | — | `docs/lop3_mapping.md` + tests; immLut=R for (L,C,R) |

### CPU oracle

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.10 | Pure-Python reference: 256 rules, periodic/fixed, single-row step | F1.1 | T0.4 | done | Grok | 2026-12-03T03:55:00Z | bootstrap | `cpu_oracle` + exhaustive truth-table tests green |
| T1.11 | Bit-packed NumPy/CPU row evolve (uint64) with halo shifts | F1.2 | T1.10 | done | Grok | 2026-12-03T05:23:00Z | — | `cpu_bitpack`; widths 31–65 + all-256@64 |
| T1.12 | Boundary drivers + expanding seed light-cone growth | F1.3 F1.4 | T1.11 | done | Grok | 2026-12-03T15:54:00Z | — | `EXPANDING` + `alternating_driver` |
| T1.13 | Uniform background evolution (non-permanent vacuum) | F1.5 | T1.12 | done | Grok | 2026-12-03T15:54:00Z | — | `background.py` + odd-rule tests |
| T1.14 | C/C++ bit-packed CPU baseline for fair benchmarks | F7.G | T1.11 | done | Grok | 2026-12-03T20:53:00Z | — | `eca_cpu_baseline`; ~4e9 CUPSS @ 1M×64 (reference-host) |

### CUDA path

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.20 | Choose binding strategy (CuPy RawKernel vs thin CUDA ext) and lock toolkit | F2.2 | T0.4 T1.1 | done | Grok | 2026-12-04T06:17:00Z | — | CuPy RawModule + `cupy-cuda12x`; see `docs/CUDA_BINDING.md` |
| T1.21 | Implement bit-packed step kernel for all 256 rules | F2.2 F2.3 F2.4 | T1.2 T1.20 T1.11 | done | Grok | 2026-12-04T06:17:00Z | — | `src/cuda/eca_step.cu` ping-pong |
| T1.22 | Host API: upload IC, evolve N gens, download row/region | F3.1 | T1.21 | done | Grok | 2026-12-04T06:17:00Z | — | `cuda_backend.evolve_cuda*` |
| T1.23 | Batched independent universes kernel | F2.5 F3.3 | T1.21 | done | Grok | 2026-12-04T06:17:00Z | — | `eca_step_u64_batched` |

### Python API / CLI / reproducibility

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.30 | Package skeleton `puente_dynamics` with Engine protocol (cpu/cuda) | F3.1 F5.5 | T1.10 | done | Grok | 2026-12-04 | — | `engine.evolve` backends cpu/cpu_oracle/cuda |
| T1.31 | Extractors: row, column, diagonal, spacetime region | F3.1 | T1.30 T1.11 | done | Grok | 2026-12-04 | — | `extractors.py` |
| T1.32 | Experiment manifest writer (JSON): rule, seed, coords, boundary, gens, backend, version | F3.6 | T1.30 | done | Grok | 2026-12-04 | — | `manifest.py` |
| T1.33 | CLI: evolve / dump / compare | F3.2 | T1.31 T1.32 | done | Grok | 2026-12-04 | — | + `bench` subcommand |
| T1.34 | Perturbation API + XOR/Hamming helpers | F3.4 F4.1 F4.6 | T1.31 | done | Grok | 2026-12-04 | — | labeled measurement |
| T1.35 | Checkpoint save/load + restart equality tests | F3.5 F8.6 | T1.32 T1.22 | done | Grok | 2026-12-04 | — | JSON + bin sidecar |

### Correctness suite

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.40 | Exhaustive local truth-table tests for all 256 rules | F8.1 | T1.10 | done | Grok | 2026-12-03 | — | Covered with LOP3 + rules tests |
| T1.41 | Width battery 31/32/33/63/64/65 vs Python oracle | F8.3 | T1.11 | done | Grok | 2026-12-03T15:54:00Z | — | `test_width_battery.py` |
| T1.42 | Expanding + background mode tests | F8.4 | T1.12 T1.13 | done | Grok | 2026-12-03T15:54:00Z | — | `test_expanding_and_drivers.py` |
| T1.43 | CPU↔CUDA bitwise identity across all 256 rules (sampled widths/gens) | F8.2 | T1.21 T1.40 | done | Grok | 2026-12-04 | — | `test_cuda_backend.py` all-256 @64 + width battery |
| T1.44 | Perturbation parity CPU vs CUDA | F8.5 | T1.34 T1.43 | done | Grok | 2026-12-04 | — | `test_cuda_perturbation.py` |

### Benchmarks & telemetry

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.50 | Benchmark harness: kernel / transfer / init / e2e split | F7.H F6.1 | T1.22 T1.14 | done | Grok | 2026-12-04 | — | `benchmarks/harness.py` |
| T1.51 | Workload A: expanding singleton CPU vs GPU | F7.A | T1.50 | done | Grok | 2026-12-04 | — | true expanding CPU + lightcone fixed proxy GPU |
| T1.52 | Workload B: large fixed width | F7.B | T1.50 | done | Grok | 2026-12-04 | — | CPU bitpack/native + CUDA split |
| T1.53 | Workload C: many small universes | F7.C | T1.23 T1.50 | done | Grok | 2026-12-04 | — | batched grid.y |
| T1.54 | NVML telemetry helper (util, VRAM, temp, power if available) | F6.1 F6.2 | T0.4 | done | Grok | 2026-12-04 | — | `telemetry.nvml_snapshot` read-only |
| T1.55 | Cancellation + max VRAM/host buffer guards | F6.4 | T1.22 | done | Grok | 2026-12-04 | — | `guards` + wired into `evolve_cuda` |

### Basic visual lab (optional)

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.60 | Minimal pygame/GLFW viewer: exact cells, NN scale, pan/zoom stub | F5.1 | T1.31 | done | Grok | 2026-12-04 | — | headless RGB + optional PNG; pan/zoom stub deferred |
| T1.61 | Wire start/pause/cancel to engine | F5.2 | T1.60 T1.55 | done | Grok | 2026-12-05 | — | `lab.LabSession` + pygame `lab` CLI; headless `--steps` |

### Milestone 1 closeout

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.90 | Write `docs/MILESTONE1_REPORT.md` with measured numbers + bottlenecks + ROI proposals | F7.* | T1.43 T1.51 T1.52 | done | Grok | 2026-12-04 | — | viz T1.60 still optional; gate T1.91 human |
| T1.91 | Owner review gate: publish/license/power-ladder authorization | F0.3 F6.5 | T1.90 | open | — | — | — | License+public remote+v0.1.0 done; power-ladder apply still human |

---

## Milestone 2+ — backlog (do not start until M1 report)

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T2.1 | Shared-memory temporal blocking prototype + measure | F2.6 | T1.90 | open | — | — | — | |
| T2.2 | CUDA Graphs / persistent kernel comparison | F2.7 | T1.90 | open | — | — | — | |
| T2.3 | Device-side observers (Hamming, XOR reduce, pattern count) | F2.8 F4.* | T1.90 | open | — | — | — | |
| T2.4 | Streaming observation API (no full spacetime host copy) | F3.7 | T1.90 | open | — | — | — | |
| T2.5 | Propagation front / velocity estimators | F4.2 | T1.90 | open | — | — | — | |
| T2.6 | Block entropy / MI / lagged correlation modules | F4.3 F4.4 | T1.90 | open | — | — | — | Measurement ≠ certificate |
| T2.7 | Dyadic-scale comparison toolkit | F4.5 | T1.90 | open | — | — | — | |
| T2.8 | Richer visual lab: multi-rule compare, diff overlay, region tools | F5.3 F5.4 | T1.61 | open | — | — | — | |
| T2.9 | Workloads D/E/F + joules metric | F7.D–F F6.3 | T1.90 T1.54 | open | — | — | — | |
| T2.10 | Power-limit ladder protocol doc + scripts (no apply) | F6.5 | T1.90 | open | — | — | — | Owner must approve apply |
| T2.11 | Public release checklist (LICENSE, NOTICE, CI, tag) | F0.3 F0.4 | T1.91 | done | Grok | 2026-12-08 | v0.1.0 | LICENSE/NOTICE/CI/push + tag `v0.1.0` |
| T2.12 | Rule-agnostic exact state-graph module: ring functional graph (cycles/transients/basins/GoE) + open-boundary preimage automaton (image words, forbidden words, surjectivity) | F4.* | T1.90 | done | Grok | 2026-12-06 | — | `state_graph.py`; verified vs brute force, all 256 rules; CLI `graph` |
| T2.13 | CUDA bitset engine for ring graph at `W` up to ~32 (device peel + pointer doubling) | F2.8 F4.* | T2.12 | open | — | — | — | Compare vs NumPy path; W>26 needs chunked/streamed bitsets |
| T2.14 | Generic K-window avoidance/preimage bitset sweeps over `2^K` states (rule-agnostic, 1 bit/state) with SCC + longest-path DP | F4.* | T2.12 | open | — | — | — | Write from the algorithm; no private research code |
| T2.15 | Cross-check harness: independent pure-Python verifier for every state-graph result (no native code) | F8.* | T2.12 | done | Grok | 2026-12-08 | — | `state_graph_verify.py` + `verify-graph` CLI; NumPy-free |

---

## Suggested parallel lanes (for multiple agents)

| Lane | Grab these first | Avoid colliding on |
|---|---|---|
| **A — Docs/design** | T1.1, T1.2, T0.5 | Kernel code |
| **B — CPU oracle** | T1.10 → T1.14, T1.40–T1.42 | CUDA files |
| **C — CUDA** | T1.20 → T1.23, T1.43 | Python API surface churn |
| **D — API/CLI** | T1.30 → T1.35 | Low-level pack formats (agree ABI first) |
| **E — Bench/viz** | T1.50–T1.55, T1.60–T1.61 | Changing kernel semantics mid-bench |

**ABI handshake (do early):** document row bit-order (MSB/LSB ↔ cell index), generation indexing, and coordinate signs in `docs/COORDINATES.md` before CUDA and API lanes diverge — add task if missing:

| ID | Task | Feature | Depends | Status | Owner | Claimed | Done | Notes |
|---|---|---|---|---|---|---|---|---|
| T1.0 | Write `docs/COORDINATES.md` (axes, bit packing endianness, gen indexing) | F3.6 | T0.2 | done | Grok | 2026-12-03 | bootstrap | Draft conventions locked for M1 |