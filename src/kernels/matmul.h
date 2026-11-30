// Owner: Saad Hussain (F3)
// Matrix multiplication kernels. All matrices are row-major FP32; weights are [in, out] (decision D1), so every
// linear layer is C[M,N] = A[M,K] @ B[K,N]. Bias is NOT applied here: bias add is a separate F4 kernel
// (fusing it into the matmul epilogue is a measured Phase-7 optimization, decision Q18).
//
// Implementations (selected with --matmul):
//   naive     : naive GEMM                          + naive GEMV          (Phase 3 baseline)
//   tiled     : 32x32 shared-memory tiled GEMM      + split-K GEMV        (PMPP tiling)
//   tiled_reg : 64x64 block tile, 4x4 register tile + split-K GEMV        (thread coarsening, Phase 6)
//   tiled_regk: 128x128 tile, 8x8 register tile, K-sliced + split-K GEMV  (Phase 7) — DEFAULT
//   cublas    : cublasSgemm                         + cublasSgemv         (reference only, decision Q15)
#pragma once

#include <string>

#include <cuda_runtime.h>

#include "kernels/half.h"

namespace gpt2::kernels {

enum class MatmulImpl { Naive, Tiled, TiledReg, TiledRegK, Cublas };

MatmulImpl parse_matmul_impl(const std::string& s);  // throws std::invalid_argument on unknown names
const char* to_string(MatmulImpl impl);

// ---- GEMM (M > 1: prefill)
void matmul_naive(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream = 0);
void matmul_tiled(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream = 0);
void matmul_tiled_reg(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream = 0);
void matmul_tiled_regk(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream = 0);
void matmul_cublas(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream = 0);

// ---- GEMV (M == 1: decode)  y[N] = x[K] @ W[K,N]
void gemv_naive(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream = 0);
void gemv_splitk(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream = 0);
void gemv_cublas(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream = 0);

// ---- Fused linear layer (Phase 7): matmul + what follows it, applied where the output element is produced, so the
// intermediate result is never written to and re-read from memory and 1-2 kernel launches per layer disappear.
//   Bias         : C  = A@B + bias
//   BiasGelu     : C  = gelu(A@B + bias)
//   BiasResidual : C += A@B + bias        (C is the residual stream)
// Only tiled_reg / tiled_regk have fused kernels; for the others use matmul() + the separate F4 kernels.
enum class Epilogue { None, Bias, BiasGelu, BiasResidual };
void linear_fused(const float* A, const float* B, const float* bias, float* C, int M, int K, int N, Epilogue epi,
                  MatmulImpl impl, cudaStream_t stream = 0);
inline bool supports_fused_epilogue(MatmulImpl i) { return i == MatmulImpl::TiledReg || i == MatmulImpl::TiledRegK; }

// FP16 weights (row stride ldb), FP32 activations and arithmetic. tiled_regk GEMM / split-K GEMV only.
void linear_half(const float* A, const half_bits* B, int ldb, const float* bias, float* C, int M, int K, int N,
                 Epilogue epi, cudaStream_t stream = 0);

// Dispatcher used by the engine: M == 1 -> the implementation's GEMV, otherwise its GEMM.
void matmul(const float* A, const float* B, float* C, int M, int K, int N, MatmulImpl impl, cudaStream_t stream = 0);

}  // namespace gpt2::kernels
