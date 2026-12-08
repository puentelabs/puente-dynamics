# Leak audit — RC0 / first public remote

**Date:** 2026-12-07  
**Tree:** `puente-dynamics` @ `25d2036` (+ CI enable commit if any)  
**Verdict:** PASS — safe to create a public GitHub remote.

## Scope

- All **71 tracked** paths (`git ls-files`)
- Content search for secrets, private research markers, absolute host paths
- Untracked / ignored trees that must stay out of the remote

## Findings

| Check | Result |
|---|---|
| Filenames: secret/credential/.env/token/private/journal/handoff/olean/prizekit | none tracked |
| Content: `APATEU`, prize-kit sources, research journals | none (deny patterns only in `.gitignore`) |
| Content: API keys / tokens / private keys | none |
| Absolute host paths (`C:\Users\…`, `e:\Cool Projects\Rule30`) | none in tracked files |
| Large binaries (>500 KiB) | none tracked |
| `.venv/`, `build-cpu/` | gitignored |
| Rule 30 research | not present; only public-safe “do not mix research trees” hygiene notes |

## Acceptable public content

- Workstation snapshot `docs/ENVIRONMENT.md` (reference-host hardware / CUDA versions)
- Benchmark JSON under `artifacts/` (CUPSS numbers only)
- Apache-2.0 `LICENSE` / `NOTICE` / SPDX headers

## Residual owner notes

- Git author email on commits is `mateo@puentelabs.org` (intentional).
- Power-limit apply remains forbidden without separate authorization.
- After remote exists: confirm Actions enabled for the org/repo and that the first CI run is green.
