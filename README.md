# Puente Dynamics

Open-source GPU-accelerated **elementary cellular automata** research laboratory for [Puente Labs](https://github.com/puentelabs).

Puente Dynamics is infrastructure for **Information Dynamics**: controlled experiments on information transport, interference, cancellation, retention, emergence, and complexity in deterministic systems.

Rule 30 is a first application. The engine is **rule-agnostic** across all 256 elementary 1-D binary rules.

> Status: **pre-alpha / Milestone 1 engine complete**. Licensed under [Apache-2.0](LICENSE). Public repo: [github.com/puentelabs/puente-dynamics](https://github.com/puentelabs/puente-dynamics). RC0 tag still optional.

## What this is / is not

| Is | Is not |
|---|---|
| Exact Boolean CA engine (CPU + CUDA) | An ML framework wrapper |
| Reproducible experiment API + CLI | A dump of private Rule 30 proofs |
| Modular analysis + optional visual lab | A toy for one rule only |

## Repository layout

```
puente-dynamics/
  src/cpu/          C/C++ bit-packed CPU reference
  src/cuda/         CUDA kernels (bit-packed, LOP3 candidates)
  src/analysis/     Native analysis helpers (optional)
  python/           Python package + CLI bindings
  app/              Optional interactive visual laboratory
  benchmarks/       CPU vs GPU protocols and results recipes
  experiments/      Public example experiments only
  tests/            Correctness + performance gates
  docs/             Features, agent tasks, design notes
```

## Agent / contributor entry point

**Grab work from [`docs/AGENT_TASKS.md`](docs/AGENT_TASKS.md).**  
Feature map: [`docs/FEATURES.md`](docs/FEATURES.md).  
Coordination rules: [`AGENTS.md`](AGENTS.md).

## Quick start (Milestone 1 target)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev]"
pytest -q
python -m puente_dynamics --help
python -m puente_dynamics selfcheck
python -m puente_dynamics lab --steps 32   # headless lab smoke
# python -m puente_dynamics lab            # pygame UI (needs [viz])
```

On reference-host the bootstrap used a local `.venv` under this repo (gitignored). Do not reuse Rule30 research interpreters.

CUDA extras and visual deps are optional (`pip install -e ".[cuda,viz]"` once pins are locked).

CPU CI draft: [`.github/workflows/ci-cpu.yml`](.github/workflows/ci-cpu.yml) (`workflow_dispatch` only until a remote is enabled).

## Hardware reference

Primary workstation **reference-host**: NVIDIA RTX 4090 (24 GB), Intel i7-13700K, 64 GB RAM, Windows 11 Pro.

See [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) for the inspected local toolchain snapshot.

## License

Copyright 2026 Puente Labs contributors. Licensed under the Apache License, Version 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

## Confidentiality

Do **not** commit private mathematical results, prize-kit internals, research journals, credentials, or gated algorithms into this tree.