// Owner: Saad Hussain (F6) — integrates the kernels of F3/F4/F5
// GPT-2 forward pass on the GPU. Weights, activations and (from Phase 5) the KV cache live in device memory;
// the host only launches kernels.
//
// The complete forward pass runs on the GPU (F3/F4/F5 kernels). step() = forward + GPU sampling (F7);
// the KV cache makes each decode step process only the newest token (F6).
#pragma once

#include <string>
#include <vector>

#include "common/gpu_profiler.h"
#include "engine/backend.h"
#include "kernels/matmul.h"
#include "loader/device_weights.h"

namespace gpt2 {

struct GpuOptions {
    kernels::MatmulImpl matmul = kernels::MatmulImpl::TiledRegK;
    bool fused_attention = true;  // online-softmax attention (Phase 7) vs the 4 unfused kernels (Phase 4)
    bool fuse_linear = true;      // fused bias/GELU/residual epilogues (tiled_reg / tiled_regk)
    bool profile = false;
    bool fp16 = false;     // FP16 weights, FP32 arithmetic (needs tiled_regk + fused attention)
    bool fp16_kv = false;  // FP16 KV cache too
};

class GpuModel final : public InferenceBackend {
public:
    GpuModel(const std::string& weights_path, const GpuOptions& opt);
    ~GpuModel() override;
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    const ModelConfig& config() const override { return w_.cfg; }
    std::string name() const override;
    void reset() override { pos_ = 0; }
    int step(const int* ids, int T, const SamplingParams& sp, float u) override;
    void dump_forward(const int* ids, int T, Dumper& dumper) override;
    std::string profile_report() const override { return prof_.report(); }

    const DeviceWeights& weights() const { return w_; }

private:
    // Forward over T tokens (host ids). all_logits: device buffer [T, V] or nullptr (last position only).
    void forward(const int* ids, int T, Dumper* dumper, float* d_all_logits);
    // out = epilogue(in @ W + bias). BiasResidual adds into `out`; unfused paths use `tmp` for the intermediate.
    // W: FP32 weight or (fp16 mode) its FP16 copy with row stride ld.
    struct Weight {
        const float* f;
        const kernels::half_bits* h;
        int ld;
    };
    void linear(const char* name, float* out, const float* in, Weight W, const float* bias, int M, int K, int N,
                kernels::Epilogue epi, float* tmp, Dumper* dumper = nullptr, const std::string& pre = {},
                const char* tmp_name = nullptr);
    bool fusing() const { return opt_.fuse_linear && kernels::supports_fused_epilogue(opt_.matmul); }
    void dump(Dumper* dumper, const std::string& name, const float* d_ptr, int rows, int cols);
    void warmup();  // loads all kernels / cuBLAS once so the first timed step is steady-state

    DeviceWeights w_;
    GpuOptions opt_;
    GpuProfiler prof_;
    int pos_ = 0;  // tokens already in the KV cache

    // device activations, sized for T = n_ctx
    int* d_ids_ = nullptr;
    float *d_x_ = nullptr, *d_ln_ = nullptr, *d_qkv_ = nullptr, *d_att_ = nullptr, *d_proj_ = nullptr,
          *d_fc_ = nullptr, *d_logits_ = nullptr;
    // KV cache [n_layer][n_head][n_ctx][head_dim] (decision D3) and attention score scratch [n_head][n_ctx][n_ctx]
    float *d_k_cache_ = nullptr, *d_v_cache_ = nullptr, *d_scores_ = nullptr;
    kernels::half_bits *d_k_half_ = nullptr, *d_v_half_ = nullptr;  // FP16 cache (fp16 mode, replaces the FP32 one)
    int* d_token_ = nullptr;  // sampled token id
};

}  // namespace gpt2
