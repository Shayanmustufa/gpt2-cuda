// Owner: Saad Hussain (F3)
// Matrix multiplication kernels. All matrices are row-major FP32; weights are [in, out] (decision D1), so every
// linear layer is C[M,N] = A[M,K] @ B[K,N]. Bias is NOT applied here: bias add is a separate F4 kernel
// (fusing it into the matmul epilogue is a measured Phase-7 optimization, decision Q18).
#pragma once

#include <string>

#include <cuda_runtime.h>

namespace gpt2::kernels {

enum class MatmulImpl { Naive, Tiled, Cublas };  // Tiled + Cublas arrive in Phase 6

MatmulImpl parse_matmul_impl(const std::string& s);  // "naive" | "tiled" | "cublas"; throws on others
const char* to_string(MatmulImpl impl);

// Naive GEMM: one thread per output element, K-loop straight from global memory.
void matmul_naive(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream = 0);

// Naive GEMV (M == 1, the decode path): one thread per output column; the warp reads 32 consecutive columns
// of each W row, so the dominant traffic (W) is coalesced.
void gemv_naive(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream = 0);

// Dispatcher used by the engine: M == 1 -> GEMV kernel, otherwise the selected GEMM implementation.
void matmul(const float* A, const float* B, float* C, int M, int K, int N, MatmulImpl impl, cudaStream_t stream = 0);

}  // namespace gpt2::kernels
