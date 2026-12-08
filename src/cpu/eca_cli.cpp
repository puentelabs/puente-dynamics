// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Puente Labs contributors

#include "eca_bitpack.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  eca_cpu_baseline selfcheck\n"
               "  eca_cpu_baseline evolve --rule N --width W --gens G [--fixed L R]\n"
               "  eca_cpu_baseline bench  --rule N --width W --gens G [--reps R]\n");
}

int selfcheck() {
  // Rule 90, width 7 singleton -> [0,0,1,0,1,0,0]
  std::uint8_t row[7] = {0, 0, 0, 1, 0, 0, 0};
  auto words = puente::cpu::pack_row(row, 7);
  std::vector<std::uint64_t> out(words.size());
  puente::cpu::step_packed(90, words.data(), out.data(), 7, puente::cpu::BoundaryMode::Periodic);
  std::uint8_t got[7];
  puente::cpu::unpack_row(out.data(), 7, got);
  const std::uint8_t expect[7] = {0, 0, 1, 0, 1, 0, 0};
  for (int i = 0; i < 7; ++i) {
    if (got[i] != expect[i]) {
      std::fprintf(stderr, "selfcheck fail at %d: got %u expect %u\n", i, got[i], expect[i]);
      return 1;
    }
  }
  std::puts("selfcheck ok");
  return 0;
}

int evolve_cmd(int argc, char** argv) {
  int rule = 30;
  std::size_t width = 63;
  std::size_t gens = 32;
  bool fixed = false;
  int fl = 0, fr = 0;
  for (int i = 0; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](int k) {
      if (i + k >= argc) {
        usage();
        std::exit(2);
      }
    };
    if (a == "--rule") {
      need(1);
      rule = std::atoi(argv[++i]);
    } else if (a == "--width") {
      need(1);
      width = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (a == "--gens") {
      need(1);
      gens = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (a == "--fixed") {
      need(2);
      fixed = true;
      fl = std::atoi(argv[++i]);
      fr = std::atoi(argv[++i]);
    } else {
      usage();
      return 2;
    }
  }
  std::vector<std::uint8_t> row(width, 0);
  if (width) row[width / 2] = 1;
  auto packed = puente::cpu::pack_row(row.data(), width);
  std::vector<std::uint64_t> a = packed;
  std::vector<std::uint64_t> b(a.size());
  auto mode = fixed ? puente::cpu::BoundaryMode::Fixed : puente::cpu::BoundaryMode::Periodic;
  auto* final_ptr = puente::cpu::evolve_packed(
      rule, a.data(), b.data(), width, gens, mode, {fl, fr});
  std::vector<std::uint8_t> out(width);
  puente::cpu::unpack_row(final_ptr, width, out.data());
  for (std::size_t i = 0; i < width; ++i) {
    std::fputc(out[i] ? '#' : '.', stdout);
  }
  std::fputc('\n', stdout);
  return 0;
}

int bench_cmd(int argc, char** argv) {
  int rule = 30;
  std::size_t width = 1ull << 20;  // 1M cells default
  std::size_t gens = 64;
  int reps = 3;
  for (int i = 0; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](int k) {
      if (i + k >= argc) {
        usage();
        std::exit(2);
      }
    };
    if (a == "--rule") {
      need(1);
      rule = std::atoi(argv[++i]);
    } else if (a == "--width") {
      need(1);
      width = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (a == "--gens") {
      need(1);
      gens = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (a == "--reps") {
      need(1);
      reps = std::atoi(argv[++i]);
    } else {
      usage();
      return 2;
    }
  }
  std::vector<std::uint8_t> row(width, 0);
  if (width) row[width / 2] = 1;
  auto packed = puente::cpu::pack_row(row.data(), width);
  std::vector<std::uint64_t> a = packed;
  std::vector<std::uint64_t> b(a.size());

  double best_s = 1e300;
  for (int r = 0; r < reps; ++r) {
    a = packed;
    auto t0 = std::chrono::steady_clock::now();
    puente::cpu::evolve_packed(
        rule, a.data(), b.data(), width, gens, puente::cpu::BoundaryMode::Periodic);
    auto t1 = std::chrono::steady_clock::now();
    double s = std::chrono::duration<double>(t1 - t0).count();
    if (s < best_s) best_s = s;
  }
  const double cell_updates = static_cast<double>(width) * static_cast<double>(gens);
  const double cups = cell_updates / best_s;
  std::printf(
      "{\"backend\":\"cpu_cpp\",\"rule\":%d,\"width\":%zu,\"gens\":%zu,\"reps\":%d,"
      "\"best_seconds\":%.6f,\"cell_updates\":%.0f,\"cups\":%.3e}\n",
      rule, width, gens, reps, best_s, cell_updates, cups);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 2;
  }
  std::string cmd = argv[1];
  if (cmd == "selfcheck") return selfcheck();
  if (cmd == "evolve") return evolve_cmd(argc - 2, argv + 2);
  if (cmd == "bench") return bench_cmd(argc - 2, argv + 2);
  usage();
  return 2;
}
