# GPT-2 inference engine from scratch in CUDA C++ — top-level build.
# Windows: .\build.ps1 (sets up MSVC 14.44 + CUDA 12.8 and runs CMake + Ninja). Ubuntu: see README.md section 3.
cmake_minimum_required(VERSION 3.26)
# Must be set BEFORE project(): enabling CUDA otherwise picks nvcc's default (sm_52).
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "RTX 4000 Ada = sm_89")
project(gpt2_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

find_package(CUDAToolkit REQUIRED)

if(MSVC)
  # Host C++: optimize, AVX2 (i7-14700 has no AVX-512), strict IEEE FP, UTF-8 sources.
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:/W3;/utf-8;/fp:precise;/arch:AVX2;/permissive->"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
  add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
  set(GPT2_OPENMP_FLAGS /openmp:llvm)
else()
  # GCC: same intent as above (AVX2, no fused multiply-add contraction, so results stay deterministic).
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-mavx2;-ffp-contract=off>")
  set(GPT2_OPENMP_FLAGS -fopenmp)
endif()
# CUDA: keep IEEE-accurate math (no --use_fast_math) so results can be compared with PyTorch.
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>")

include_directories(${CMAKE_SOURCE_DIR}/src)

# ---------------------------------------------------------------- Phase 0
add_executable(smoke_test src/apps/smoke_test.cu)

# ---------------------------------------------------------------- Phase 1: weights (F1) + tokenizer (F2)
# Host-only core: no CUDA dependency, shared by CPU baselines, GPU engine and tools.
add_library(gpt2_core STATIC
  src/loader/weights.cpp
  src/tokenizer/pretokenize.cpp
  src/tokenizer/tokenizer.cpp)

# GPU-side loader (device upload + wte transpose kernel).
add_library(gpt2_gpu_core STATIC src/loader/device_weights.cu)
target_link_libraries(gpt2_gpu_core PUBLIC gpt2_core gpt2_kernels CUDA::cudart)

add_executable(inspect_weights src/apps/inspect_weights.cpp)
target_link_libraries(inspect_weights PRIVATE gpt2_gpu_core)

add_executable(tokenize src/apps/tokenize_main.cpp)
target_link_libraries(tokenize PRIVATE gpt2_core)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE gpt2_core)

# ---------------------------------------------------------------- Phase 2: CPU model (F8) + generation loop (F6)
# Backend-independent generation loop, used by every backend.
add_library(gpt2_engine STATIC src/engine/generate.cpp)
target_link_libraries(gpt2_engine PUBLIC gpt2_core)

# CPU reference implementation. Compiled WITHOUT OpenMP => serial baseline. Also the reference for GPU tests.
set(CPU_MODEL_SOURCES src/cpu/cpu_ops.cpp src/cpu/cpu_model.cpp src/cpu/cpu_sampler.cpp)
add_library(gpt2_cpu_serial STATIC ${CPU_MODEL_SOURCES})
target_link_libraries(gpt2_cpu_serial PUBLIC gpt2_engine)

add_executable(gpt2_cpu src/apps/gpt2_cpu_main.cpp)
target_link_libraries(gpt2_cpu PRIVATE gpt2_cpu_serial)

# ---------------------------------------------------------------- Phase 3: first GPU kernels (F3 naive, F4)
add_library(gpt2_kernels STATIC
  src/kernels/matmul.cu         # Saad   F3
  src/kernels/attention.cu      # Saad   F5  (Phase 4)
  src/kernels/attention_fused.cu # Saad  F5  (Phase 7)
  src/kernels/half.cu           # FP16 stretch (Phase 7)
  src/kernels/elementwise.cu    # Shayan F4
  src/kernels/layernorm.cu      # Shayan F4
  src/kernels/sampling.cu)      # Shayan F7  (Phase 5)
target_link_libraries(gpt2_kernels PUBLIC CUDA::cudart CUDA::cublas)  # cuBLAS = reference backend only (Q15)

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE gpt2_kernels gpt2_cpu_serial)

add_executable(test_sampling tests/test_sampling.cu)
target_link_libraries(test_sampling PRIVATE gpt2_kernels gpt2_cpu_serial)

# ---------------------------------------------------------------- Phase 6: benchmarks + OpenMP baseline (F8)
add_executable(bench_kernels bench/bench_kernels.cu)
target_link_libraries(bench_kernels PRIVATE gpt2_kernels)

# OpenMP CPU baseline: the SAME sources as gpt2_cpu_serial, compiled with OpenMP (MSVC: /openmp:llvm, decision Q24).
add_library(gpt2_cpu_omp_lib STATIC ${CPU_MODEL_SOURCES})
target_compile_options(gpt2_cpu_omp_lib PRIVATE ${GPT2_OPENMP_FLAGS})
target_link_libraries(gpt2_cpu_omp_lib PUBLIC gpt2_engine)

add_executable(gpt2_cpu_omp src/apps/gpt2_cpu_main.cpp)
target_compile_options(gpt2_cpu_omp PRIVATE ${GPT2_OPENMP_FLAGS})
target_link_libraries(gpt2_cpu_omp PRIVATE gpt2_cpu_omp_lib)
if(NOT MSVC)
  target_link_options(gpt2_cpu_omp PRIVATE -fopenmp)  # links libgomp
endif()

# GPU engine (Saad F6): the whole forward pass on the GPU (Phase 4: no CPU code involved any more).
add_library(gpt2_gpu_engine STATIC src/engine/gpu_model.cu)
target_link_libraries(gpt2_gpu_engine PUBLIC gpt2_kernels gpt2_gpu_core gpt2_engine)

add_executable(gpt2 src/apps/gpt2_main.cpp)
target_link_libraries(gpt2 PRIVATE gpt2_gpu_engine)
