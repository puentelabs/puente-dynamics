# Coordinates and packing conventions

**Status:** draft for Milestone 1. Changing this after CUDA+CPU land requires a migration note.

## Cells and space

- One-dimensional elementary CA on sites indexed by integers `x`.
- For a finite row of width `W` stored densely, valid sites are `x = 0, 1, …, W-1`.
- **Larger `x` is to the right** (increasing index).
- Neighborhood for site `x` at generation `t`:
  - `left = s(t, x-1)`, `center = s(t, x)`, `right = s(t, x+1)`
  - under the active boundary mode.

## Time

- Generation `t = 0` is the initial configuration.
- One synchronous update produces generation `t+1`.
- Spacetime diagrams drawn with **time downward** (row `t` below row `t-1`) unless a caller requests otherwise. Metadata must record the choice.

## Bits and words

- Cell values are Booleans / bits `{0,1}` with `1 = black/on`, `0 = white/off` (Wolfram diagram convention).
- Bit-packed rows use **`uint64` words** by default (`uint32` allowed for tests).
- Within a word, **bit `k` (LSB = bit 0)** stores site `base + k`, where `base` is a multiple of the word width.
  - Example: word 0 holds sites `0..63` with site `0` in the least-significant bit.
- Partial final words: unused high bits must be **zero** and ignored by kernels.
- Endianness of multi-byte host dumps: **little-endian** file bytes; document in experiment manifests.

## Boundary modes

| Mode | Meaning |
|---|---|
| `periodic` | `s(t, -1) = s(t, W-1)`, `s(t, W) = s(t, 0)` |
| `fixed` | Left/right ghost cells held to configured constants |
| `driven` | Ghost cells supplied by a callable/driver schedule `d(t, side)` |
| `expanding` | Finite support grown by one site on each side per generation (radius-1 light cone). Exterior is a uniform bit that itself evolves under the rule (`next_background`); never assume permanent white vacuum. API: `ExpandingState` / `step_expanding`. |

## Rule numbering

- Wolfram elementary rule `R ∈ 0..255`.
- Local triple `(left, center, right)` as bits `4*L + 2*C + 1*R` selects bit `R` of the rule byte (bit 0 = neighborhood 000, bit 7 = neighborhood 111).
- PTX `lop3.b32` immLut mapping is specified in `docs/prior_art.md` / tests under task T1.2.

## Reproducibility fields (minimum)

Every experiment manifest must record: `rule`, `width` or expanding policy, `boundary`, `seed`/`ic_hash`, `t0`, `generations`, `backend`, `pack="uint64-lsb0"`, `coords="x-right-t-down"`, `software_version`.