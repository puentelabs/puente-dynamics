# SPDX / source-header policy (stub)

**Status:** policy stub for Milestone 0 (`T0.5`). No `LICENSE` file until the owner chooses one ([`LICENSE.RECOMMENDATION.md`](../LICENSE.RECOMMENDATION.md)).

## Intent

When a license is approved, source files SHOULD carry a short SPDX header so scanners and redistributors can identify terms without reading the whole tree.

## Recommended header (after license approval)

For Python / C / C++ / CUDA:

```text
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) Puente Labs contributors
```

(Use `//` instead of `#` in C/C++/CUDA.)

Until then:

- Do **not** add SPDX identifiers that claim a license we have not published.
- New files may omit headers, or use a non-asserting marker:

```text
# Copyright (c) Puente Labs contributors
# License: pending owner decision — see LICENSE.RECOMMENDATION.md
```

## Scope

| Path | Expectation |
|---|---|
| `python/puente_dynamics/**` | First-party; headers after license |
| `src/cpu/**`, `src/cuda/**` | First-party; headers after license |
| Vendored / adapted third-party | Record in `docs/third_party/`; keep upstream license text |

## NOTICE

A root `NOTICE` file is reserved for Apache-style attribution once licensing is approved. Until then, third-party notes live under [`docs/third_party/`](third_party/README.md).
