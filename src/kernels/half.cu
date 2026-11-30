// Owner: Saad Hussain (F3) — FP32 <-> FP16 conversion kernels
#include "kernels/half.h"

#include "common/cuda_check.h"
#include "kernels/half_util.cuh"

namespace gpt2::kernels {

namespace {

__global__ void to_half_kernel(const float* __restrict__ in, __half* __restrict__ out, int rows, int cols, int ld) {
    const size_t n = static_cast<size_t>(rows) * ld;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t r = i / ld, c = i % ld;
        out[i] = __float2half(c < static_cast<size_t>(cols) ? in[r * cols + c] : 0.0f);
    }
}

__global__ void to_float_kernel(const __half* __restrict__ in, float* __restrict__ out, int rows, int cols, int ld) {
    const size_t n = static_cast<size_t>(rows) * cols;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = __half2float(in[(i / cols) * ld + i % cols]);
}

int grid_for(size_t n) {
    const size_t blocks = (n + 255) / 256;
    return static_cast<int>(blocks < 65535 ? blocks : 65535);
}

}  // namespace

void float_to_half(const float* in, half_bits* out, int rows, int cols, int ld, cudaStream_t stream) {
    to_half_kernel<<<grid_for(static_cast<size_t>(rows) * ld), 256, 0, stream>>>(in, reinterpret_cast<__half*>(out), rows,
                                                                                cols, ld);
    CUDA_CHECK_LAST();
}

void half_to_float(const half_bits* in, float* out, int rows, int cols, int ld, cudaStream_t stream) {
    to_float_kernel<<<grid_for(static_cast<size_t>(rows) * cols), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(in), out, rows, cols, ld);
    CUDA_CHECK_LAST();
}

}  // namespace gpt2::kernels
