// Owner: Shayan Mustafa (F7)
// Sampling on the GPU: greedy, temperature and top-k. Semantics are identical to the CPU reference
// (cpu/cpu_sampler.cpp, defined in common/sampling_params.h), so the same seed gives the same tokens.
#pragma once

#include <cuda_runtime.h>

#include "common/sampling_params.h"

namespace gpt2::kernels {

// Writes the chosen token id to d_out (device int). u: host-drawn uniform in [0, 1) (ignored for greedy).
// greedy (or temperature <= 0): argmax, lowest id on ties.
// otherwise: keep exactly k tokens ranked by (logit desc, id asc) (k <= 0 or k >= V: all), softmax with
//            temperature, inverse CDF walking the kept tokens in ascending token-id order.
void sample(const float* d_logits, int V, const SamplingParams& p, float u, int* d_out, cudaStream_t stream = 0);

}  // namespace gpt2::kernels
