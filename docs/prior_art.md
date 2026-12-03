# Prior art — GPU elementary CA and Information Dynamics tooling

**Task:** T1.1 · **Status:** complete for Milestone 1 scoping  
**Policy:** reuse techniques, not confidential Rule 30 research. Attribute licenses before vendoring code.

## 1. Bit packing / “packet coding”

Packing many binary cells into `uint32`/`uint64` words is the standard way to cut memory traffic for elementary and small-state CA. Each thread (or CPU word) updates many sites with shifts and masks; only a few bits near word boundaries need the neighboring word.

**Evidence.** Cagigas et al., *Efficient simulation execution of cellular automata on GPU* (Sim. Model. Pract. Theory, 2022) and the accompanying CUDA samples ([dcagigas/GPU-Cellular-Automata](https://github.com/dcagigas/GPU-Cellular-Automata)) compare baseline, LUT, AN5D temporal blocking, and packet coding on 2-D automata. Packet coding was often **faster than temporal blocking** for their memory-bound cases (reported ~3–4× over a naïve GPU baseline in that paper’s setting).

**Puente Dynamics takeaway.** Milestone 1 defaults to **64 cells / `uint64`**, LSB = lowest site index (`docs/COORDINATES.md`). CUDA should mirror the same layout. Do not assume packing always beats an optimized CPU — measure (F7).

## 2. Temporal blocking (shared-memory multi-step)

Load a spatial tile plus halo into shared memory and advance several generations per kernel to amortize global loads. The valid interior shrinks by the light-cone radius each micro-step (for radius-1 ECA, one cell per side per step).

Useful when arithmetic is cheap and bandwidth dominates; less automatic for **very wide 1-D rows** with simple Boolean rules, where a bit-packed streaming kernel may already be bandwidth-friendly. Schedule as **M2 experiment** (T2.1), not a Milestone 1 dependency.

## 3. CUDA LOP3 (`lop3.b32`)

PTX `lop3.b32 d, a, b, c, immLut` evaluates an arbitrary 3-input Boolean on bitplanes. `immLut` is an 8-bit truth table; see [`docs/lop3_mapping.md`](lop3_mapping.md) for the exact Wolfram ↔ immLut correspondence (task T1.2).

For elementary CA, a single LOP3 can implement **any** of the 256 rules on packed left/center/right bitplanes if operands are ordered correctly. This is preferable to eight masked LUT branches on the GPU.

## 4. CuPy `RawKernel` / `RawModule`

CuPy lets us ship PTX/CUDA C kernels from Python without a full extension module first — attractive on Windows + RTX 4090 while the ABI stabilizes. Prefer **CUDA 12.x** wheels aligned with the workstation’s `nvcc` 12.4 unless 13.x is validated (`docs/ENVIRONMENT.md`).

Still avoid TF/PyTorch for the CA step: the hot path is Boolean bitops, not GEMM.

## 5. CellPyLib

[CellPyLib](https://github.com/lantunes/cellpylib) (Apache-2.0) is a CPU-oriented Python CA toolkit with Wolfram-compatible elementary rules and some information-theoretic helpers. Use it as:

- a **behavioral reference** for diagrams / entropy-style *measurements*;
- inspiration for analysis APIs (F4),

not as the GPU engine. Do not confuse its metrics with formal certificates.

## 6. Taichi and tensor-core CA

Taichi is a possible alternate backend for exploration. Tensor-core approaches (e.g. CAT for large-radius weighted neighborhoods) are **out of scope** for binary radius-1 ECA in Milestone 1 — revisit only if measurements justify it.

## 7. Classical CPU bit-parallel ECA

Bit-parallel “three copies shifted” updates (left/center/right registers) are folklore for Rule 30/90/150 on CPUs. Our `cpu_bitpack.step_packed_vectorized` follows that pattern with explicit word-halo exchange so it stays comparable to the future CUDA kernel.

## What we will / will not copy

| Reuse | Avoid |
|---|---|
| Packet-coding / halo-shift ideas | Dropping large foreign engines into tree without license review |
| LOP3 immLut construction from NVIDIA PTX ISA | Silent all-white vacuum for rules with evolving backgrounds |
| CellPyLib *measurement* ideas (reimplemented) | Private Rule 30 proofs, journals, prize-kit internals |

## References (non-exhaustive)

1. NVIDIA Parallel Thread Execution ISA — `lop3` logic instruction.  
2. Cagigas-Muñiz et al., SIMPAT 2022; code: `dcagigas/GPU-Cellular-Automata`.  
3. CellPyLib — `lantunes/cellpylib` (Apache-2.0).  
4. Survey discussions of temporal blocking / AN5D in GPU stencil literature.  
5. CAT (tensor-core CA) — useful contrast for large-radius models, not M1 ECA.