# Feature map

Features are product capabilities. Implementation work is tracked as claimable tasks in [`AGENT_TASKS.md`](AGENT_TASKS.md).

Legend: **M1** = first milestone · **M2+** = later · **P0/P1/P2** = priority inside a milestone.

---

## F0 — Project & open-source hygiene

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F0.1 | Isolated git repo, public-safe layout | M1 P0 | Done at bootstrap |
| F0.2 | Agent-claimable task board | M1 P0 | This docs pair |
| F0.3 | License decision + NOTICE | M2 | Owner only |
| F0.4 | CI (lint + CPU tests) | M1 P1 | GitHub Actions when remote exists |
| F0.5 | Reproducible env lock (venv/conda) | M1 P0 | Do not touch global Python |

## F1 — CPU reference engine (oracle)

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F1.1 | All 256 ECA local maps | M1 P0 | Exhaustive truth tables |
| F1.2 | Bit-packed 32/64-bit rows | M1 P0 | Word-boundary safe |
| F1.3 | Boundary modes: periodic, fixed, driven | M1 P0 | |
| F1.4 | Expanding finite-seed evolution | M1 P0 | Dynamic width / light-cone |
| F1.5 | Non-white uniform backgrounds | M1 P1 | Rules that evolve vacuum |
| F1.6 | Batched independent universes (CPU) | M1 P2 | Correctness + baseline perf |

## F2 — CUDA engine

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F2.1 | Survey prior art (CAE, LOP3, CuPy, Taichi, CellPyLib) | M1 P0 | Short design note |
| F2.2 | Bit-packed CUDA step kernel (all 256 rules) | M1 P0 | Verify Wolfram↔PTX LOP3 LUT |
| F2.3 | Ping-pong device buffers | M1 P0 | No mandatory full history |
| F2.4 | Neighbor-word shifts + halo exchange | M1 P0 | Widths 31–65 tests |
| F2.5 | Batched universes on GPU | M1 P1 | |
| F2.6 | Shared-memory temporal blocking | M2 | Measure first |
| F2.7 | CUDA Graphs / persistent kernels | M2 | Compare vs launch |
| F2.8 | Device-side reductions/observers | M2 | Keep analysis on GPU |

## F3 — Experiment API & CLI

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F3.1 | Python API: rule, IC, evolve, extractors | M1 P0 | Rows/cols/diags/regions |
| F3.2 | CLI entrypoint | M1 P1 | |
| F3.3 | Parallel ICs / batch evolve | M1 P1 | |
| F3.4 | Controlled perturbations + diff trajectories | M1 P1 | |
| F3.5 | Checkpoints / resume | M1 P2 | Metadata + exact state |
| F3.6 | Repro manifest (rule, seed, coords, backend, version) | M1 P0 | |
| F3.7 | Streaming observations (no full spacetime to host) | M2 | |

## F4 — Information Dynamics analysis

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F4.1 | Hamming distance / XOR fields | M1 P1 | Mark as measurement |
| F4.2 | Propagation fronts & directional velocities | M2 | |
| F4.3 | Pattern / run-length distributions | M2 | |
| F4.4 | Block entropy, MI, lagged correlation | M2 | Not certificates |
| F4.5 | Dyadic-scale comparisons | M2 | |
| F4.6 | Pluggable observer interface | M1 P1 | Engine-agnostic hooks |

## F5 — Interactive visual laboratory

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F5.1 | Exact pixel spacetime view (nearest-neighbor) | M1 P1 | Optional dependency |
| F5.2 | Rule/IC editors, start/pause/cancel | M1 P2 | |
| F5.3 | Zoom/pan + region inspect | M2 | Keep cell access when downsampled |
| F5.4 | Perturbation difference overlay | M2 | |
| F5.5 | Headless mode always available | M1 P0 | Viz never required |

## F6 — Telemetry & hardware protection

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F6.1 | Report util / VRAM / time / CUPSS | M1 P1 | NVML if available |
| F6.2 | Temp / power / memory-temp when available | M1 P2 | |
| F6.3 | Cell-updates per joule | M2 | Needs power samples |
| F6.4 | Cancellation + memory ceilings | M1 P1 | |
| F6.5 | Power-limit ladder protocol (150–300 W) | M2 | **Execute only with owner OK** |

## F7 — Benchmark suite

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F7.A | Expanding singleton | M1 P1 | |
| F7.B | Large fixed width | M1 P1 | |
| F7.C | Many small universes | M1 P2 | |
| F7.D | Batched single-bit perturbations | M2 | |
| F7.E | Pattern/analysis workloads | M2 | |
| F7.F | Checkpointed selective observations | M2 | |
| F7.G | Optimized CPU baseline (C++/C#) | M1 P1 | Fair comparison |
| F7.H | Split kernel vs H2D/D2H vs e2e timing | M1 P1 | No speedup claims pre-measure |

## F8 — Correctness gates

| ID | Feature | Milestone | Notes |
|---|---|---|---|
| F8.1 | Exhaustive 256 truth tables | M1 P0 | |
| F8.2 | CPU↔GPU all-rule comparison | M1 P0 | |
| F8.3 | Widths 31,32,33,63,64,65 | M1 P0 | |
| F8.4 | Expanding + background modes | M1 P0 | |
| F8.5 | Perturbation / pattern parity vs CPU | M1 P1 | |
| F8.6 | Checkpoint restart equivalence | M1 P2 | |
| F8.7 | Zero unexplained discrepancies policy | M1 P0 | Standing rule |