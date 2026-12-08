# License decision

**Chosen:** [Apache License 2.0](LICENSE) (owner approval 2026-12-07).

Still owner-gated for RC0: public remote, first push, CI push/PR triggers, and any power-limit apply. See `T1.91` / `T2.11` in [`docs/AGENT_TASKS.md`](docs/AGENT_TASKS.md).

## Why Apache-2.0

| Option | Role |
|---|---|
| **Apache-2.0 (selected)** | Permissive; explicit patent grant; common for scientific/infra GPU code |
| MIT | Shorter alternative if patent language were unwanted |
| BSD-3-Clause | Also fine; no advantage over Apache-2.0 here |

Copyleft (GPL/LGPL) was declined for the core engine so derivatives are not forced open. Optional `pygame` stays an LGPL `[viz]` extra and is not vendored.
