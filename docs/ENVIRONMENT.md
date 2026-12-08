# Environment snapshot — reference development host

Inspected 2026-12-03 (read-only). Do not treat this as a pinned lockfile.

| Component | Observed |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB, WDDM |
| Driver / NVIDIA-SMI | 621.14 |
| CUDA UMD (nvidia-smi) | 13.5 |
| `CUDA_PATH` | `...\CUDA\v13.2` |
| Installed toolkits | 11.8, 12.3, 12.4, 13.2 |
| `nvcc` on PATH (first) | 12.4.131 (`CUDA\v12.4`) |
| Host CPU | Intel Core i7-13700K (per workstation profile) |
| System RAM | 64 GB (per workstation profile) |
| OS | Windows 11 Pro |
| Python seen | Miniconda `python.exe`; local CPython 3.10; Windows `py` launcher |

## Dependency posture

- Prefer an **isolated** venv/conda env named `puente-dynamics` (create when implementing M1).
- Prefer **CuPy** or thin CUDA extensions for Boolean kernels — not TensorFlow/PyTorch.
- Match CuPy wheel to a chosen toolkit (likely **CUDA 12.x** via `nvcc` 12.4 unless 13.x builds are validated).
- Keep Rule30 research Python trees untouched.

## Milestone 1 CUDA lock (2026-12-04)

| Item | Value |
|---|---|
| Binding | CuPy `RawModule` + NVRTC (`docs/CUDA_BINDING.md`) |
| Wheel in `.venv` | `cupy-cuda12x` 14.2.0 (runtime API 12090) |
| Kernel source | `src/cuda/eca_step.cu` (no host C++ headers; NVRTC-safe) |
| Device | RTX 4090 compute 8.9 |

## Safety

- Idle observation at inspection: ~29°C, ~38 W / 480 W cap, ~2.7 GiB VRAM in use by desktop processes.
- No power-limit changes, clocks, or stress runs without owner approval.
- Benchmark power ladder (150/200/250/300 W / default) is protocol-only until authorized.