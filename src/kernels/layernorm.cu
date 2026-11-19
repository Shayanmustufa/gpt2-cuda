// Owner: Shayan Mustafa (F4)
#include "kernels/layernorm.h"

#include "common/cuda_check.h"
#include "kernels/block_reduce.cuh"

namespace gpt2::kernels {

namespace {

constexpr int kBlock = 256;

// One block per row. Pass 1: mean. Pass 2: variance around the mean (two-pass = numerically safer than
// E[x^2] - E[x]^2, important because GPT-2's residual stream has a few channels with very large values).
// Pass 3: normalize + affine. The row (d <= 1600 floats) is re-read from global memory/L1 each pass.
__global__ void layernorm_kernel(float* __restrict__ out, const float* __restrict__ in, const float* __restrict__ w,
                                 const float* __restrict__ b, int d, float eps) {
    __shared__ float buf[kBlock];
    const float* x = in + static_cast<size_t>(blockIdx.x) * d;
    float* o = out + static_cast<size_t>(blockIdx.x) * d;

    float s = 0.0f;
    for (int i = threadIdx.x; i < d; i += kBlock) s += x[i];
    const float mean = block_sum<kBlock>(s, buf) / d;

    float v = 0.0f;
    for (int i = threadIdx.x; i < d; i += kBlock) {
        const float c = x[i] - mean;
        v += c * c;
    }
    const float var = block_sum<kBlock>(v, buf) / d;
    const float rstd = 1.0f / sqrtf(var + eps);

    for (int i = threadIdx.x; i < d; i += kBlock) o[i] = (x[i] - mean) * rstd * w[i] + b[i];
}

}  // namespace

void layernorm(float* out, const float* in, const float* w, const float* b, int T, int d, float eps,
               cudaStream_t stream) {
    layernorm_kernel<<<T, kBlock, 0, stream>>>(out, in, w, b, d, eps);
    CUDA_CHECK_LAST();
}

}  // namespace gpt2::kernels
