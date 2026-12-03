# Wolfram elementary rules ↔ PTX `lop3.b32` immLut

**Task:** T1.2 · Verified by `tests/correctness/test_lop3_mapping.py`.

## PTX convention

```
lop3.b32 d, a, b, c, immLut;
```

- Operands `(a, b, c)` are bitplanes **(A, B, C)**.
- `immLut` is an 8-bit constant. For neighborhood bits `ABC` written as an integer
  `n = 4*A + 2*B + 1*C` (range 0…7), the output bit is `(immLut >> n) & 1`.
- Equivalently, NVIDIA’s construction:

```text
ta, tb, tc = 0xF0, 0xCC, 0xAA
immLut = F(ta, tb, tc)
```

for the Boolean function `F` implemented by the instruction.

## Wolfram elementary rule

For rule number `R ∈ 0…255` and neighborhood `(left, center, right)`:

```text
n = 4*left + 2*center + 1*right
next = (R >> n) & 1
```

Bit 0 of `R` is neighborhood `000`; bit 7 is `111`.

## Exact correspondence

If CUDA/CPU LOP3 operands are bound as:

| LOP3 operand | CA bitplane |
|---|---|
| `a` | `left` |
| `b` | `center` |
| `c` | `right` |

then **`immLut = R`** (the Wolfram rule number itself).

### Proof sketch

Both systems use the same enumeration `n = 4*A+2*B+C` with output bit `n` of an 8-bit table. Wolfram stores that table as `R`; PTX stores it as `immLut`. Aligning `(A,B,C)=(left,center,right)` makes the tables identical.

### Rule 30 check

Boolean form: `left XOR (center OR right)`.

```text
immLut = 0xF0 ^ (0xCC | 0xAA) = 0xF0 ^ 0xEE = 0x1E = 30
```

### Rule 90 check

`left XOR right` (center unused):

```text
immLut = 0xF0 ^ 0xAA = 0x5A = 90
```

## Incorrect orderings

Any permutation of `(left, center, right)` onto `(a,b,c)` generally yields a **different** elementary rule. Always document operand order in kernels and manifests.

## CPU mirror

`puente_dynamics.lop3.imm_lut_for_rule` and `apply_lop3_bits` implement the same table for host-side checks before CUDA lands.