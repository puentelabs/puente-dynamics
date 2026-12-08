// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Puente Labs contributors

#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace puente::cpu {

inline constexpr std::size_t kWordBits = 64;

enum class BoundaryMode : int {
  Periodic = 0,
  Fixed = 1,
};

struct FixedBoundary {
  int left = 0;
  int right = 0;
};

inline std::size_t words_for_width(std::size_t width) {
  return (width + kWordBits - 1) / kWordBits;
}

inline void apply_last_mask(std::uint64_t* words, std::size_t nwords, std::size_t width) {
  if (nwords == 0) return;
  const std::size_t rem = width % kWordBits;
  if (rem != 0) {
    words[nwords - 1] &= (rem == 64) ? ~0ull : ((1ull << rem) - 1ull);
  }
}

/** Pack dense 0/1 bits (LSB of each byte) into uint64 words, LSB = site 0. */
std::vector<std::uint64_t> pack_row(const std::uint8_t* bits, std::size_t width);

/** Unpack to dense 0/1 bytes. */
void unpack_row(const std::uint64_t* words, std::size_t width, std::uint8_t* out);

/**
 * One generation, bit-parallel. Matches Python `step_packed_vectorized`
 * for Periodic / Fixed boundaries (COORDINATES.md packing).
 */
void step_packed(
    int rule,
    const std::uint64_t* in,
    std::uint64_t* out,
    std::size_t width,
    BoundaryMode mode,
    FixedBoundary fixed = {});

/** Evolve in-place ping-pong for `generations` steps. Returns final buffer pointer (== a or b). */
std::uint64_t* evolve_packed(
    int rule,
    std::uint64_t* a,
    std::uint64_t* b,
    std::size_t width,
    std::size_t generations,
    BoundaryMode mode,
    FixedBoundary fixed = {});

}  // namespace puente::cpu
