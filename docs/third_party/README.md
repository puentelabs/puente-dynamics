# Third-party research & attribution notes

First-party code is **Apache-2.0** ([`LICENSE`](../../LICENSE), [`NOTICE`](../../NOTICE)). Expand this file before any release that vendors or adapts external source.

**Policy:** reuse *techniques* freely; do not copy confidential Rule 30 research; attribute licenses before vendoring source.

## Tracked references (no vendored source yet)

| Project / paper | License (upstream) | How we use it | Local notes |
|---|---|---|---|
| Cagigas et al. / GPU-Cellular-Automata | Check upstream repo | Bit-packing / packet-coding ideas | [`../prior_art.md`](../prior_art.md) |
| CellPyLib | Apache-2.0 | Behavioral / API inspiration; not the engine | prior_art §5 |
| CuPy | MIT | Runtime binding for CUDA kernels | [`../CUDA_BINDING.md`](../CUDA_BINDING.md) |
| NumPy | BSD-3-Clause | Host arrays / packing | — |
| pygame (optional) | LGPL | Optional viz extra only | Keep optional; headless path has no pygame |

## Vendoring checklist (when copying code)

1. Record upstream URL, commit/tag, and license file path here.
2. Keep original copyright / license text next to the vendored files.
3. Note any modifications in a short `ADAPTATIONS.md` beside the vendor tree.
4. Do not mix private prize-kit Lean/proof material into this repository.

## Empty vendor tree

No third-party source is vendored in Milestone 1. This directory holds documentation only until a concrete vendor lands.
