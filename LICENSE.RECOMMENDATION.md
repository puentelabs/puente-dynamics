# License recommendation (owner decision pending)

**Do not publish a LICENSE file until the owner chooses one.**

Recommendation for eventual Puente Labs open-source release:

| Option | Why |
|---|---|
| **Apache License 2.0** (preferred) | Permissive; explicit patent grant; common for scientific/infra GPU code; compatible with most downstream use. |
| MIT | Simpler permissive alternative if patent language is unwanted. |
| BSD-3-Clause | Also fine for academic redistribution. |

Avoid copyleft (GPL/LGPL) unless there is a deliberate reason to force reciprocal sharing of derivative engines.

When licensing is approved:

1. Add the chosen `LICENSE` at the repository root.
2. Add SPDX identifiers to source file headers if desired.
3. Record third-party notices for any vendored/adapted code (CAE, CellPyLib ideas, etc.) in `NOTICE` or `docs/third_party.md`.
