// Owner: Saad Hussain (F6)
// Common interface implemented by every backend (CPU serial, CPU OpenMP, GPU). The generation loop
// (engine/generate.h) only talks to this interface, so all backends run the exact same algorithm.
#pragma once

#include <string>

#include "common/dump.h"
#include "common/model_config.h"
#include "common/sampling_params.h"

namespace gpt2 {

class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;
    virtual const ModelConfig& config() const = 0;
    virtual std::string name() const = 0;

    // Clears the KV cache (start of a new sequence).
    virtual void reset() = 0;

    // Feeds T tokens at the next positions (T > 1: prefill of the prompt, T == 1: one decode step),
    // appends their K/V to the cache, and samples the next token from the last position's logits using
    // the host-provided uniform u. Returns the sampled token id.
    virtual int step(const int* ids, int T, const SamplingParams& sp, float u) = 0;

    // Verification (F9): fresh forward over T tokens that dumps every intermediate tensor and the
    // logits of ALL positions. Resets the cache first.
    virtual void dump_forward(const int* ids, int T, Dumper& dumper) = 0;

    // Per-kernel breakdown text (GPU backend with --profile); empty otherwise.
    virtual std::string profile_report() const { return {}; }
};

}  // namespace gpt2
