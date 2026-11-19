// Owner: Shayan Mustafa (F4)
// Embedding + element-wise kernels. These are purely memory-bound (1 FLOP-ish per 8-12 bytes moved), so each
// uses one thread per element with consecutive threads touching consecutive addresses (fully coalesced).
// Grid-stride loops keep every kernel correct for any size with a capped grid.
#include "kernels/elementwise.h"

#include "common/cuda_check.h"

namespace gpt2::kernels {

namespace {

constexpr int kBlock = 256;

int grid_for(size_t n) {
    const size_t blocks = (n + kBlock - 1) / kBlock;
    return static_cast<int>(blocks < 65535 * 8 ? blocks : 65535 * 8);
}

__global__ void embedding_kernel(float* __restrict__ out, const int* __restrict__ ids, int T, int pos0,
                                 const float* __restrict__ wte, const float* __restrict__ wpe, int d) {
    const size_t n = static_cast<size_t>(T) * d;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(i / d), c = static_cast<int>(i % d);
        out[i] = wte[static_cast<size_t>(ids[t]) * d + c] + wpe[static_cast<size_t>(pos0 + t) * d + c];
    }
}

__global__ void bias_add_kernel(float* __restrict__ x, const float* __restrict__ bias, int M, int N) {
    const size_t n = static_cast<size_t>(M) * N;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] += bias[i % N];
}

__global__ void residual_add_kernel(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] += y[i];
}

__global__ void gelu_kernel(float* __restrict__ x, size_t n) {
    const float c = 0.7978845608028654f;  // sqrt(2 / pi)
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
    }
}

}  // namespace

void embedding(float* out, const int* ids, int T, int pos0, const float* wte, const float* wpe, int d,
               cudaStream_t stream) {
    embedding_kernel<<<grid_for(static_cast<size_t>(T) * d), kBlock, 0, stream>>>(out, ids, T, pos0, wte, wpe, d);
    CUDA_CHECK_LAST();
}

void bias_add(float* x, const float* bias, int M, int N, cudaStream_t stream) {
    bias_add_kernel<<<grid_for(static_cast<size_t>(M) * N), kBlock, 0, stream>>>(x, bias, M, N);
    CUDA_CHECK_LAST();
}

void residual_add(float* x, const float* y, size_t n, cudaStream_t stream) {
    residual_add_kernel<<<grid_for(n), kBlock, 0, stream>>>(x, y, n);
    CUDA_CHECK_LAST();
}

void gelu(float* x, size_t n, cudaStream_t stream) {
    gelu_kernel<<<grid_for(n), kBlock, 0, stream>>>(x, n);
    CUDA_CHECK_LAST();
}

}  // namespace gpt2::kernels
