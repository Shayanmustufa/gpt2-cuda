// Owner: Shayan Mustafa (F7)
// CPU sampler: the CPU baselines' sampler AND the reference for the GPU sampling kernels.
// Semantics are defined in common/sampling_params.h.
#pragma once

#include <vector>

#include "common/sampling_params.h"

namespace gpt2::cpu {

class Sampler {
public:
    // logits: [V]. u: uniform in [0, 1) drawn on the host (ignored for greedy).
    int sample(const float* logits, int V, const SamplingParams& p, float u);

private:
    std::vector<int> idx_;     // scratch: candidate token ids
    std::vector<double> w_;    // scratch: unnormalized probabilities
};

int argmax(const float* logits, int V);  // lowest index wins ties

}  // namespace gpt2::cpu
