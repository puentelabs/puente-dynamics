// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Puente Labs contributors

// Bit-packed elementary CA step (uint64 words). Matches CPU COORDINATES.md packing.
// NVRTC-friendly: no host C++ headers.

typedef unsigned long long u64;

__device__ __forceinline__ u64 eca_word_step(u64 center, u64 left_cross, u64 right_cross, int rule) {
  const u64 left = (center << 1) | left_cross;
  const u64 right = (center >> 1) | right_cross;
  u64 acc = 0;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    if (((rule >> n) & 1) == 0) continue;
    const u64 want_l = (u64)((n >> 2) & 1);
    const u64 want_c = (u64)((n >> 1) & 1);
    const u64 want_r = (u64)(n & 1);
    const u64 lm = want_l ? left : ~left;
    const u64 cm = want_c ? center : ~center;
    const u64 rm = want_r ? right : ~right;
    acc |= (lm & cm & rm);
  }
  return acc;
}

extern "C" __global__ void eca_step_u64(
    const u64* __restrict__ in,
    u64* __restrict__ out,
    int nwords,
    int width,
    int rule,
    int mode,  // 0=periodic, 1=fixed
    int fixed_left,
    int fixed_right) {
  const int wi = blockIdx.x * blockDim.x + threadIdx.x;
  if (wi >= nwords || width <= 0) return;

  const int rem = width % 64;
  u64 center = in[wi];
  if (wi == nwords - 1 && rem != 0) {
    center &= (1ull << rem) - 1ull;
  }

  u64 left_cross = 0;
  u64 right_cross = 0;
  if (wi > 0) left_cross = in[wi - 1] >> 63;
  if (wi + 1 < nwords) right_cross = (in[wi + 1] & 1ull) << 63;

  if (mode == 0) {
    if (wi == 0) {
      u64 last = in[nwords - 1];
      if (rem != 0) last &= (1ull << rem) - 1ull;
      left_cross = rem ? ((last >> (rem - 1)) & 1ull) : (last >> 63);
    }
    if (wi == nwords - 1) {
      const u64 first = in[0] & 1ull;
      right_cross = rem ? (first << (rem - 1)) : (first << 63);
    }
  } else {
    if (wi == 0) left_cross = (u64)(fixed_left & 1);
    if (wi == nwords - 1) {
      const int last_pos = rem ? (rem - 1) : 63;
      right_cross = ((u64)(fixed_right & 1)) << last_pos;
    }
  }

  u64 acc = eca_word_step(center, left_cross, right_cross, rule);
  if (wi == nwords - 1 && rem != 0) acc &= (1ull << rem) - 1ull;
  out[wi] = acc;
}

extern "C" __global__ void eca_step_u64_batched(
    const u64* __restrict__ in,
    u64* __restrict__ out,
    int nwords,
    int width,
    int rule,
    int mode,
    int fixed_left,
    int fixed_right,
    int batch) {
  const int b = blockIdx.y;
  if (b >= batch) return;
  const int wi = blockIdx.x * blockDim.x + threadIdx.x;
  if (wi >= nwords || width <= 0) return;

  const u64* in_b = in + ((unsigned long long)b) * (unsigned long long)nwords;
  u64* out_b = out + ((unsigned long long)b) * (unsigned long long)nwords;

  const int rem = width % 64;
  u64 center = in_b[wi];
  if (wi == nwords - 1 && rem != 0) center &= (1ull << rem) - 1ull;

  u64 left_cross = 0;
  u64 right_cross = 0;
  if (wi > 0) left_cross = in_b[wi - 1] >> 63;
  if (wi + 1 < nwords) right_cross = (in_b[wi + 1] & 1ull) << 63;

  if (mode == 0) {
    if (wi == 0) {
      u64 last = in_b[nwords - 1];
      if (rem != 0) last &= (1ull << rem) - 1ull;
      left_cross = rem ? ((last >> (rem - 1)) & 1ull) : (last >> 63);
    }
    if (wi == nwords - 1) {
      const u64 first = in_b[0] & 1ull;
      right_cross = rem ? (first << (rem - 1)) : (first << 63);
    }
  } else {
    if (wi == 0) left_cross = (u64)(fixed_left & 1);
    if (wi == nwords - 1) {
      const int last_pos = rem ? (rem - 1) : 63;
      right_cross = ((u64)(fixed_right & 1)) << last_pos;
    }
  }

  u64 acc = eca_word_step(center, left_cross, right_cross, rule);
  if (wi == nwords - 1 && rem != 0) acc &= (1ull << rem) - 1ull;
  out_b[wi] = acc;
}
