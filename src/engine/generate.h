// Owner: Saad Hussain (F6)
// Backend-independent autoregressive generation loop: prefill(prompt) -> token, then decode one token per step.
#pragma once

#include <functional>
#include <vector>

#include "common/sampling_params.h"
#include "engine/backend.h"

namespace gpt2 {

struct GenerateOptions {
    int max_new_tokens = 64;
    bool stop_at_eot = true;  // stop when <|endoftext|> is generated (benchmarks use --ignore-eot)
    int eot_id = 50256;
    SamplingParams sampling;
};

struct GenerateResult {
    std::vector<int> tokens;      // generated tokens only (prompt excluded)
    int prompt_len = 0;
    double prefill_ms = 0;        // prompt forward + first sample (= time to first token)
    std::vector<double> step_ms;  // each decode step (one token in, one token out)
    bool clamped = false;         // max_new_tokens reduced to fit the context window (decision Q21)

    double decode_ms_total() const;
    double decode_tok_per_s() const;  // decode throughput (excludes prefill)
};

// Calls on_token(id) as soon as each token is produced (for streaming output).
// Throws std::invalid_argument if the prompt is empty or longer than n_ctx.
GenerateResult generate(InferenceBackend& backend, const std::vector<int>& prompt, const GenerateOptions& opt,
                        const std::function<void(int)>& on_token = nullptr);

}  // namespace gpt2
