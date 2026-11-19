// Owner: shared (all members)
// Error-checking macros for CUDA runtime and cuBLAS calls. Every CUDA API call in the project is wrapped.
#pragma once

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                       \
    do {                                                                                       \
        cudaError_t err_ = (call);                                                             \
        if (err_ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_),       \
                         __FILE__, __LINE__, cudaGetErrorString(err_));                        \
            std::exit(EXIT_FAILURE);                                                           \
        }                                                                                      \
    } while (0)

// Check for kernel launch errors (launch-config problems are reported immediately; execution errors on next sync).
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

#define CUBLAS_CHECK(call)                                                                     \
    do {                                                                                       \
        int status_ = static_cast<int>(call);                                                  \
        if (status_ != 0) {                                                                    \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", status_, __FILE__, __LINE__);   \
            std::exit(EXIT_FAILURE);                                                           \
        }                                                                                      \
    } while (0)

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
