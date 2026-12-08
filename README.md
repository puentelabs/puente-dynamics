# Puente Dynamics

Open-source GPU-accelerated **elementary cellular automata** research laboratory for [Puente Labs](https://github.com/puentelabs).

Puente Dynamics is infrastructure for **Information Dynamics**: controlled experiments on information transport, interference, cancellation, retention, emergence, and complexity in deterministic systems.

Rule 30 is a first application. The engine is **rule-agnostic** across all 256 elementary 1-D binary rules.

> Status: **[v0.1.0](https://github.com/puentelabs/puente-dynamics/releases/tag/v0.1.0)** — Milestone 1 engine. Licensed under [Apache-2.0](LICENSE).

## What this is / is not

| Is | Is not |
|---|---|
| Exact Boolean CA engine (CPU + CUDA) | An ML framework wrapper |
| Reproducible experiment API + CLI | A dump of private Rule 30 proofs |
| Modular analysis + optional visual lab | A toy for one rule only |

## Install

**CPU only** (correctness + CLI; CI path):

```bash
git clone https://github.com/puentelabs/puente-dynamics.git
cd puente-dynamics
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix:    source .venv/bin/activate
pip install -U pip
pip install -r requirements/cpu-dev.txt
pip install -e .
pytest -q -m "not cuda"
python -m puente_dynamics selfcheck
```

**CUDA** (optional, NVIDIA GPU + CUDA 12.x toolkit/driver matching CuPy):

```bash
pip install -e ".[cuda]"
# or: pip install -r requirements/cuda.txt
pytest -q                    # includes @pytest.mark.cuda when a device is present
python -m puente_dynamics evolve --rule 30 --width 63 --generations 32 --singleton --backend cuda
```

**Viz** (optional pygame lab UI; LGPL dependency, not vendored):

```bash
pip install -e ".[viz]"
python -m puente_dynamics lab            # Space=start/pause, C=cancel, R=reset
python -m puente_dynamics lab --steps 32 # headless smoke
```

Pinned wheels for this release live under [`requirements/`](requirements/). Editable install still uses [`pyproject.toml`](pyproject.toml) ranges for day-to-day development.

## Quick tour

```bash
python -m puente_dynamics evolve --rule 30 --width 63 --generations 40 --singleton --backend cpu
python -m puente_dynamics compare --rule 30 --width 63 --generations 20 --singleton
python -m puente_dynamics graph --rule 110 --width 14 --image-n 10
python -m puente_dynamics bench --out artifacts/bench.json
python -m puente_dynamics verify-graph --widths 4,6,8
```

## Known limits (v0.1.0)

- **CUDA expanding boundary** is not native; use CPU expanding, or the fixed light-cone proxy (`W = 1 + 2G` with vacuum ghosts) for GPU timings.
- **Small single-universe widths** are often launch-bound on GPU and can lose to the C++/NumPy CPU path; prefer large fixed width or batched ICs.
- **Ring state-graph** NumPy path is practical through about `W ≤ 26`; the pure-Python verifier checks through `W ≤ 20`.
- Bench CUPSS figures are **machine measurements**, not product guarantees (see [`docs/MILESTONE1_REPORT.md`](docs/MILESTONE1_REPORT.md)).
- Optional **pygame** is LGPL; keep it an extra so the core stays Apache-2.0.

## Repository layout

```
puente-dynamics/
  src/cpu/          C/C++ bit-packed CPU reference
  src/cuda/         CUDA kernels (CuPy / NVRTC)
  python/           Python package + CLI
  tests/            Correctness + harness smokes
  docs/             Features, agent tasks, design notes
  requirements/     Pinned install snippets for v0.1.0
  artifacts/        Checked-in bench JSON samples
  benchmarks/       Protocols / recipes
```

## Agent / contributor entry point

**Grab work from [`docs/AGENT_TASKS.md`](docs/AGENT_TASKS.md).**  
Feature map: [`docs/FEATURES.md`](docs/FEATURES.md).  
Coordination rules: [`AGENTS.md`](AGENTS.md).

## Hardware reference

Reference development host used for Milestone 1 numbers: NVIDIA RTX 4090 (24 GB), Intel i7-13700K, 64 GB RAM, Windows 11 Pro.  
Toolchain snapshot: [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).  
CPU CI: [`.github/workflows/ci-cpu.yml`](.github/workflows/ci-cpu.yml) (Python 3.10 / 3.12).

## License

Copyright 2026 Puente Labs contributors. Licensed under the Apache License, Version 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

## Confidentiality

Do **not** commit private mathematical results, prize-kit internals, research journals, credentials, or gated algorithms into this tree.
