# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

cmake_minimum_required(VERSION 3.16)
project(puente_dynamics_cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(eca_bitpack STATIC eca_bitpack.cpp eca_bitpack.hpp)
target_include_directories(eca_bitpack PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(eca_cpu_baseline eca_cli.cpp)
target_link_libraries(eca_cpu_baseline PRIVATE eca_bitpack)

# Optional shared lib for future ctypes bindings (same objects).
add_library(eca_bitpack_shared SHARED eca_bitpack.cpp eca_bitpack.hpp)
target_include_directories(eca_bitpack_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(eca_bitpack_shared PROPERTIES OUTPUT_NAME eca_bitpack)

install(TARGETS eca_cpu_baseline RUNTIME DESTINATION bin)
