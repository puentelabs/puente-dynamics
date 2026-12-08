# SPDX / source-header policy

**License:** Apache-2.0 (see [`LICENSE`](../LICENSE), [`NOTICE`](../NOTICE)).

## Required header for first-party source

Python / PowerShell / CMake:

```text
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors
```

C / C++ / CUDA:

```text
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Puente Labs contributors
```

Apply to new files under `python/`, `src/`, `tests/`, `tools/`, and `app/` when created. Existing first-party sources should carry the same two-line header.

## Scope

| Path | Expectation |
|---|---|
| `python/puente_dynamics/**`, `src/**`, `tests/**`, `tools/**` | First-party Apache-2.0 |
| Vendored / adapted third-party | Record in `docs/third_party/`; keep upstream license text |
| Optional runtime deps (NumPy, CuPy, pygame) | Not vendored; listed in `NOTICE` |

## NOTICE

Root [`NOTICE`](../NOTICE) holds Apache-style attribution. Expand it when any third-party source is vendored.
