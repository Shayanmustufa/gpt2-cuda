// Owner: Shayan Mustafa (F8)
// Full GPT-2 forward pass on the CPU with a KV cache (decision Q23): prefill (T prompt tokens) and decode
// (T = 1) share the same code path; only T differs. Mirrors the GPU engine structure.
#pragma once

#include <string>
#include <vector>

#include "cpu/cpu_sampler.h"
#include "engine/backend.h"
#include "loader/weights.h"

namespace gpt2::cpu {

class CpuModel final : public InferenceBackend {
public:
    // Keeps a reference to `weights`; it must outlive the model.
    explicit CpuModel(const HostWeights& weights);

    const ModelConfig& config() const override { return cfg_; }
    std::string name() const override;
    void reset() override { pos_ = 0; }
    int step(const int* ids, int T, const SamplingParams& sp, float u) override;
    void dump_forward(const int* ids, int T, Dumper& dumper) override;

    // Runs T tokens through the model at positions pos..pos+T-1 and appends their K/V to the cache.
    // Returns the logits of the last position ([V], owned by the model). If all_logits is not null it must
    // hold T*V floats and receives the logits of every position.
    const float* forward(const int* ids, int T, Dumper* dumper = nullptr, float* all_logits = nullptr);
    int pos() const { return pos_; }

private:
    const ModelConfig cfg_;
    const ParamPtrs& p_;
    int pos_ = 0;  // number of tokens already in the KV cache
    Sampler sampler_;

    // activations, sized for T = n_ctx
    std::vector<float> x_, ln_, qkv_, att_, proj_, fc_, scores_, logits_;
    // KV cache: [n_layer][n_head][n_ctx][head_dim]
    std::vector<float> k_cache_, v_cache_;
};

}  // namespace gpt2::cpu
