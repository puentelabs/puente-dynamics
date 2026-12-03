# Puente Dynamics — agent coordination

This repository is **public-facing scientific infrastructure**. Keep it isolated from confidential Rule 30 research archives, private journals, proof certificates, gated algorithms, credentials, and unpublished results.

## How to grab work

1. Read [`docs/FEATURES.md`](docs/FEATURES.md) for the product map.
2. Open [`docs/AGENT_TASKS.md`](docs/AGENT_TASKS.md) and claim an **open** task whose dependencies are `done`.
3. Claim protocol (edit `docs/AGENT_TASKS.md` in the same PR/commit wave):
   - Set `Status` → `claimed`
   - Set `Owner` → your agent/human name
   - Set `Claimed` → ISO-8601 UTC timestamp
4. Work only inside this repository. Do not modify Rule30 research trees, WSL distros, global GPU clocks/power limits, or unrelated projects.
5. When finished: set `Status` → `done`, link the commit/PR, note residual risks in `Notes`.
6. If blocked >30 minutes on environment/hardware/license/spend: stop and escalate to the owner.

## Hard rules

- Exact Boolean CA semantics; no diffusion/approximate viz pretending to be cells.
- CPU reference oracle remains authoritative for correctness.
- No TensorFlow/PyTorch default for the CA engine.
- No overclocking, undervolting, or power-limit changes without explicit owner approval.
- No push to public remotes, license publication, or paid cloud spend without owner go-ahead.
- Prefer small, reviewable commits. Do not rewrite unrelated history.

## Milestone gate

Milestone 1 is complete only when: CPU oracle + bit-packed CUDA path + correctness suite green + controlled CPU/GPU benchmark numbers recorded + optional basic pixel viz runnable headlessly-or-with-GUI.