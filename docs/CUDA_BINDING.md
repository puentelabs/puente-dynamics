# CUDA binding & toolkit lock (task T1.20)

## Decision (Milestone 1)

| Choice | Value |
|---|---|
| Binding | **CuPy `RawModule` / RawKernel** (Python-first, no custom extension yet) |
| Toolkit for kernels | **CUDA 12.4** (`nvcc` 12.4.131 on PATH) |
| Wheel | `cupy-cuda12x` in the project `.venv` |
| Device | RTX 4090 (sm_89), driver 621.14 |
| Fallback later | Thin CUDA extension / NVRTC only if RawModule proves limiting |

## Why not TensorFlow/PyTorch

The hot path is exact Boolean bit-parallelism (`uint64` words + LOP3), not GEMM.

## Why not a custom `.pyd` first

CuPy gets us device buffers, streams, and kernel launch with less Windows packaging friction while the ABI (`docs/COORDINATES.md`, LOP3 operand order) is still settling. A native extension remains an M2 option.

## Environment notes

- System `CUDA_PATH` may point at **13.2**; Milestone 1 kernels target **12.4** features only.
- Do not install CuPy into global/conda bases used by Rule30 research — only `.venv` under this repo.
- Optional extra: `pip install -e ".[cuda]"` once `pyproject.toml` pins are updated.

## Kernel contract

- Packing: `uint64`, LSB = lowest site index (same as CPU).
- Rule: Wolfram `R`; LOP3 operands `(a,b,c) = (left, center, right)` ⇒ `immLut = R`.
- Boundaries (M1): `periodic` and `fixed` (constant ghosts). Driven/expanding stay on CPU until T2+.
- Storage: ping-pong device buffers; no mandatory full spacetime history.