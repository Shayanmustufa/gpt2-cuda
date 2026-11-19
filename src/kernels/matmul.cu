// Owner: Saad Hussain (F3)
#include "kernels/matmul.h"

#include <stdexcept>

#include "common/cuda_check.h"

namespace gpt2::kernels {

namespace {

// C[m, n] = sum_k A[m, k] * B[k, n].
// threadIdx.x walks n, so the 32 threads of a warp read 32 consecutive floats of a B row (coalesced, one
// 128-byte transaction) and all read the same A[m, k] (a broadcast). No data reuse beyond the caches:
// every thread streams a full row of A and a full column of B from global memory — the baseline that the
// tiled shared-memory kernel (Phase 6) improves on.
__global__ void matmul_naive_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                    int M, int K, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    const float* a = A + static_cast<size_t>(m) * K;
    const float* b = B + n;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += a[k] * b[static_cast<size_t>(k) * N];
    C[static_cast<size_t>(m) * N + n] = acc;
}

// y[n] = sum_k x[k] * W[k, n]. Same access pattern as above with M = 1: each thread owns one output column.
// Decode is memory-bound (each weight is read once per token), so the goal is coalesced W reads.
__global__ void gemv_naive_kernel(const float* __restrict__ x, const float* __restrict__ W, float* __restrict__ y,
                                  int K, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += x[k] * W[static_cast<size_t>(k) * N + n];
    y[n] = acc;
}

}  // namespace

MatmulImpl parse_matmul_impl(const std::string& s) {
    if (s == "naive") return MatmulImpl::Naive;
    if (s == "tiled") return MatmulImpl::Tiled;
    if (s == "cublas") return MatmulImpl::Cublas;
    throw std::invalid_argument("unknown --matmul '" + s + "' (naive|tiled|cublas)");
}

const char* to_string(MatmulImpl impl) {
    switch (impl) {
        case MatmulImpl::Naive: return "naive";
        case MatmulImpl::Tiled: return "tiled";
        case MatmulImpl::Cublas: return "cublas";
    }
    return "?";
}

void matmul_naive(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(ceil_div(N, block.x), ceil_div(M, block.y));
    matmul_naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, K, N);
    CUDA_CHECK_LAST();
}

void gemv_naive(const float* x, const float* W, float* y, int K, int N, cudaStream_t stream) {
    constexpr int kBlock = 256;
    gemv_naive_kernel<<<ceil_div(N, kBlock), kBlock, 0, stream>>>(x, W, y, K, N);
    CUDA_CHECK_LAST();
}

void matmul(const float* A, const float* B, float* C, int M, int K, int N, MatmulImpl impl, cudaStream_t stream) {
    if (M == 1) {
        gemv_naive(A, B, C, K, N, stream);
        return;
    }
    switch (impl) {
        case MatmulImpl::Naive: matmul_naive(A, B, C, M, K, N, stream); return;
        case MatmulImpl::Tiled:
        case MatmulImpl::Cublas: throw std::runtime_error(std::string("--matmul ") + to_string(impl) + " arrives in Phase 6");
    }
}

}  // namespace gpt2::kernels
