// Owner: Shayan Mustafa (F4)
#pragma once

#include <cuda_runtime.h>

namespace gpt2::kernels {

// out[t, :] = (in[t, :] - mean) / sqrt(var + eps) * w + b   for T rows of width d (biased variance).
// Baseline: one block per row, shared-memory tree reductions for the mean and the variance (two passes).
void layernorm(float* out, const float* in, const float* w, const float* b, int T, int d, float eps,
               cudaStream_t stream = 0);

}  // namespace gpt2::kernels
