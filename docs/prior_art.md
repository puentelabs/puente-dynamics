# Prior art notes (task T1.1)

**Status:** stub — claim `T1.1` to expand. Keep citations and license notes accurate.

## Topics to cover

1. **CAE / CUDA CA engines** — bit packing, halo exchange, multi-cell words.
2. **Temporal blocking** — shared-memory multi-step tiles; when it wins vs bandwidth.
3. **CuPy `RawKernel` / `RawModule`** — practical path on Windows + RTX 4090 without a full custom extension first.
4. **PTX `lop3.b32`** — 3-input Boolean LUT; map Wolfram 8-bit rule to immLut carefully (operand order!).
5. **CellPyLib** — information-theoretic analyses to inspire *measurement* modules (not to vendor GPL if incompatible).
6. **Taichi** — optional comparison lane; not the default engine.

## Reuse policy

- Prefer re-implementing small techniques over vendoring large frameworks.
- Any copied code requires license-compatible attribution in `NOTICE` (once licensing is chosen).
- Do not import confidential Rule 30 research code into this repository.
