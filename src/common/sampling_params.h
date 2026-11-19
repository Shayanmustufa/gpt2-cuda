// Owner: Shayan Mustafa (F7)
// Sampling configuration shared by every backend. Semantics (identical on CPU and GPU):
//   greedy           : argmax of the logits (lowest token id wins ties)
//   otherwise        : p ∝ exp((logit - max) / temperature), restricted to the top_k largest logits
//                      (top_k <= 0 means the full vocabulary). Exactly k tokens are kept, ranked by
//                      (logit desc, token id asc). The token is chosen by inverse CDF with the host-provided
//                      uniform u in [0,1), walking the kept tokens in ASCENDING TOKEN ID order.
#pragma once

#include <cstdint>

namespace gpt2 {

struct SamplingParams {
    bool greedy = false;
    float temperature = 1.0f;
    int top_k = 40;
    uint64_t seed = 42;
};

}  // namespace gpt2
