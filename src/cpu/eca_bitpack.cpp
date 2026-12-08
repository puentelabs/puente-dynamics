// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Puente Labs contributors

#include "eca_bitpack.hpp"

#include <cstring>

namespace puente::cpu {
namespace {

inline int rule_bit(int rule, int n) { return (rule >> n) & 1; }

}  // namespace

std::vector<std::uint64_t> pack_row(const std::uint8_t* bits, std::size_t width) {
  const std::size_t nwords = words_for_width(width);
  std::vector<std::uint64_t> out(nwords, 0);
  for (std::size_t i = 0; i < width; ++i) {
    if (bits[i] & 1u) {
      out[i / kWordBits] |= (1ull << (i % kWordBits));
    }
  }
  return out;
}

void unpack_row(const std::uint64_t* words, std::size_t width, std::uint8_t* out) {
  for (std::size_t i = 0; i < width; ++i) {
    out[i] = static_cast<std::uint8_t>((words[i / kWordBits] >> (i % kWordBits)) & 1ull);
  }
}

void step_packed(
    int rule,
    const std::uint64_t* in,
    std::uint64_t* out,
    std::size_t width,
    BoundaryMode mode,
    FixedBoundary fixed) {
  const std::size_t nwords = words_for_width(width);
  if (width == 0 || nwords == 0) return;

  std::vector<std::uint64_t> center(in, in + nwords);
  apply_last_mask(center.data(), nwords, width);

  std::vector<std::uint64_t> left_cross(nwords, 0), right_cross(nwords, 0);
  if (nwords >= 2) {
    for (std::size_t i = 1; i < nwords; ++i) {
      left_cross[i] = center[i - 1] >> (kWordBits - 1);
    }
    for (std::size_t i = 0; i + 1 < nwords; ++i) {
      right_cross[i] = (center[i + 1] & 1ull) << (kWordBits - 1);
    }
  }

  const std::size_t rem = width % kWordBits;
  if (mode == BoundaryMode::Periodic) {
    left_cross[0] = center[nwords - 1] >> (kWordBits - 1);
    if (rem != 0) {
      left_cross[0] = (center[nwords - 1] >> (rem - 1)) & 1ull;
    }
    right_cross[nwords - 1] = (center[0] & 1ull) << (kWordBits - 1);
    if (rem != 0) {
      right_cross[nwords - 1] = (center[0] & 1ull) << (rem - 1);
    }
  } else {
    left_cross[0] = static_cast<std::uint64_t>(fixed.left & 1);
    const std::size_t last_pos = rem ? (rem - 1) : (kWordBits - 1);
    right_cross[nwords - 1] = static_cast<std::uint64_t>(fixed.right & 1) << last_pos;
  }

  std::memset(out, 0, nwords * sizeof(std::uint64_t));
  for (std::size_t wi = 0; wi < nwords; ++wi) {
    const std::uint64_t c = center[wi];
    const std::uint64_t l = (c << 1) | left_cross[wi];
    const std::uint64_t r = (c >> 1) | right_cross[wi];
    std::uint64_t acc = 0;
    for (int n = 0; n < 8; ++n) {
      if (!rule_bit(rule, n)) continue;
      const std::uint64_t want_l = static_cast<std::uint64_t>((n >> 2) & 1);
      const std::uint64_t want_c = static_cast<std::uint64_t>((n >> 1) & 1);
      const std::uint64_t want_r = static_cast<std::uint64_t>(n & 1);
      const std::uint64_t lm = want_l ? l : ~l;
      const std::uint64_t cm = want_c ? c : ~c;
      const std::uint64_t rm = want_r ? r : ~r;
      acc |= (lm & cm & rm);
    }
    out[wi] = acc;
  }
  apply_last_mask(out, nwords, width);
}

std::uint64_t* evolve_packed(
    int rule,
    std::uint64_t* a,
    std::uint64_t* b,
    std::size_t width,
    std::size_t generations,
    BoundaryMode mode,
    FixedBoundary fixed) {
  std::uint64_t* cur = a;
  std::uint64_t* nxt = b;
  for (std::size_t t = 0; t < generations; ++t) {
    step_packed(rule, cur, nxt, width, mode, fixed);
    std::uint64_t* tmp = cur;
    cur = nxt;
    nxt = tmp;
  }
  return cur;
}

}  // namespace puente::cpu
