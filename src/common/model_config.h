// Owner: Syed Farhan Ali (F1) — shared by every backend
// Model hyper-parameters, read from the header of the weight file (decision Q12: no JSON parser needed).
#pragma once

#include <cstdint>

namespace gpt2 {

struct ModelConfig {
    int n_layer = 0;     // transformer blocks
    int n_head = 0;      // attention heads
    int d_model = 0;     // embedding width (n_embd)
    int n_ctx = 0;       // max sequence length (1024)
    int vocab_size = 0;  // 50257
    float ln_eps = 1e-5f;

    int head_dim() const { return d_model / n_head; }
};

}  // namespace gpt2
