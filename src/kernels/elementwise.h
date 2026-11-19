// Owner: Shayan Mustafa (F4)
// Embedding and element-wise kernels. Row-major FP32, device pointers.
#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace gpt2::kernels {

// out[t, :] = wte[ids[t], :] + wpe[pos0 + t, :]     (ids: device array of T token ids)
void embedding(float* out, const int* ids, int T, int pos0, const float* wte, const float* wpe, int d,
               cudaStream_t stream = 0);

// x[m, n] += bias[n]    for an [M, N] matrix
void bias_add(float* x, const float* bias, int M, int N, cudaStream_t stream = 0);

// x[i] += y[i]
void residual_add(float* x, const float* y, size_t n, cudaStream_t stream = 0);

// x[i] = gelu_tanh(x[i])   (HF "gelu_new")
void gelu(float* x, size_t n, cudaStream_t stream = 0);

}  // namespace gpt2::kernels
