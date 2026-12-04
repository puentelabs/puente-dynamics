# CUDA kernels

Bit-packed elementary CA (`eca_step.cu`), loaded via CuPy `RawModule`
(`puente_dynamics.cuda_backend`). See `docs/CUDA_BINDING.md`.

Build/runtime: project `.venv` with `cupy-cuda12x`; kernels compile through CuPy/NVRTC
against the active GPU (RTX 4090 / sm_89).
