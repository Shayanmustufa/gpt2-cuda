// Owner: Shayan Mustafa (F4)
#pragma once

#include <cuda_runtime.h>

#include "kernels/block_reduce.cuh"

namespace gpt2::kernels {

// out[t, :] = (in[t, :] - mean) / sqrt(var + eps) * w + b   for T rows of width d (biased variance).
// One block per row, two-pass mean/variance.
//   ReduceImpl::Tree : Phase-3 baseline — shared-memory tree reductions, the row is re-read from global 3 times.
//   ReduceImpl::Warp : Phase-6 (default) — the row is read from global ONCE into shared memory, warp-shuffle
//                      reductions.
void layernorm(float* out, const float* in, const float* w, const float* b, int T, int d, float eps,
               cudaStream_t stream = 0, ReduceImpl impl = ReduceImpl::Warp);

}  // namespace gpt2::kernels
