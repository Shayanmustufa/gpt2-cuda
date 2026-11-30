// Owner: Shayan Mustafa (F4)
#include "kernels/layernorm.h"

#include "common/cuda_check.h"

namespace gpt2::kernels {

namespace {

constexpr int kBlock = 256;

// Baseline (Phase 3). Pass 1: mean. Pass 2: variance around the mean (two-pass = numerically safer than
// E[x^2] - E[x]^2, important because GPT-2's residual stream has a few channels with very large values).
// Pass 3: normalize + affine. The row is re-read from global memory (L1/L2) in every pass.
__global__ void layernorm_tree_kernel(float* __restrict__ out, const float* __restrict__ in,
                                      const float* __restrict__ w, const float* __restrict__ b, int d, float eps) {
    __shared__ float buf[kBlock];
    const float* x = in + static_cast<size_t>(blockIdx.x) * d;
    float* o = out + static_cast<size_t>(blockIdx.x) * d;
    float s = 0.0f;
    for (int i = threadIdx.x; i < d; i += kBlock) s += x[i];
    const float mean = block_sum<kBlock, false>(s, buf) / d;
    float v = 0.0f;
    for (int i = threadIdx.x; i < d; i += kBlock) {
        const float c = x[i] - mean;
        v += c * c;
    }
    const float rstd = 1.0f / sqrtf(block_sum<kBlock, false>(v, buf) / d + eps);
    for (int i = threadIdx.x; i < d; i += kBlock) o[i] = (x[i] - mean) * rstd * w[i] + b[i];
}

// Optimized (Phase 6). Same two-pass math, but the row is loaded from global memory ONCE into dynamic shared
// memory (d <= 1600 floats = 6.4 KB) and both reductions use warp shuffles (2 barriers each instead of 9).
__global__ void layernorm_warp_kernel(float* __restrict__ out, const float* __restrict__ in,
                                      const float* __restrict__ w, const float* __restrict__ b, int d, float eps) {
    extern __shared__ float row[];  // d floats
    __shared__ float buf[32];
    const float* x = in + static_cast<size_t>(blockIdx.x) * d;
    float* o = out + static_cast<size_t>(blockIdx.x) * d;
    float s = 0.0f;
    for (int i = threadIdx.x; i < d; i += kBlock) {
        const float v = x[i];
        row[i] = v;
        s += v;
    }
    const float mean = block_sum<kBlock, true>(s, buf) / d;  // its barriers also publish row[]
    float v = 0.0f;
    for (int i = threadIdx.x; i < d; i += kBlock) {
        const float c = row[i] - mean;
        v += c * c;
    }
    const float rstd = 1.0f / sqrtf(block_sum<kBlock, true>(v, buf) / d + eps);
    for (int i = threadIdx.x; i < d; i += kBlock) o[i] = (row[i] - mean) * rstd * w[i] + b[i];
}

}  // namespace

void layernorm(float* out, const float* in, const float* w, const float* b, int T, int d, float eps,
               cudaStream_t stream, ReduceImpl impl) {
    if (impl == ReduceImpl::Warp) {
        layernorm_warp_kernel<<<T, kBlock, d * sizeof(float), stream>>>(out, in, w, b, d, eps);
    } else {
        layernorm_tree_kernel<<<T, kBlock, 0, stream>>>(out, in, w, b, d, eps);
    }
    CUDA_CHECK_LAST();
}

}  // namespace gpt2::kernels
