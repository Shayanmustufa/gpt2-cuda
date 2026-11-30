// Owner: Saad Hussain (F6)
#include "engine/gpu_model.h"

#include <stdexcept>

#include "common/cuda_check.h"
#include "kernels/attention.h"
#include "kernels/elementwise.h"
#include "kernels/layernorm.h"
#include "kernels/sampling.h"

namespace gpt2 {

GpuModel::GpuModel(const std::string& weights_path, const GpuOptions& opt)
    : w_(load_device_weights(weights_path)), opt_(opt) {
    const ModelConfig& c = w_.cfg;
    const size_t C = c.n_ctx, d = c.d_model;
    if (opt_.fp16) {
        if (opt_.matmul != kernels::MatmulImpl::TiledRegK || !opt_.fused_attention)
            throw std::invalid_argument("--dtype fp16 needs --matmul tiled_regk and --attention fused");
        convert_to_half(w_);
    }
    CUDA_CHECK(cudaMalloc(&d_ids_, C * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_x_, C * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ln_, C * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_, C * 3 * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_att_, C * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_proj_, C * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fc_, C * 4 * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_, static_cast<size_t>(c.vocab_size) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_token_, sizeof(int)));
    const size_t cache = static_cast<size_t>(c.n_layer) * C * d;  // = L * H * n_ctx * head_dim
    if (opt_.fp16_kv) {
        CUDA_CHECK(cudaMalloc(&d_k_half_, cache * sizeof(kernels::half_bits)));
        CUDA_CHECK(cudaMalloc(&d_v_half_, cache * sizeof(kernels::half_bits)));
    } else {
        CUDA_CHECK(cudaMalloc(&d_k_cache_, cache * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v_cache_, cache * sizeof(float)));
    }
    if (!opt_.fused_attention)  // only the unfused kernels materialize the score matrix (XL: 105 MB)
        CUDA_CHECK(cudaMalloc(&d_scores_, kernels::attention_scratch_floats(c.n_head, c.n_ctx, 0) * sizeof(float)));
    warmup();
}

// One-time costs must not land inside the first measured prefill: CUDA 12 loads each kernel lazily on its first
// launch, and cuBLAS creates its handle/workspace on the first call. Run both code paths once (T = 2 -> GEMM path,
// then T = 1 -> GEMV path + attention over the cache + sampling), then clear the cache.
void GpuModel::warmup() {
    const int ids[2] = {464, 2068};
    SamplingParams greedy;
    greedy.greedy = true;
    step(ids, 2, greedy, 0.0f);
    step(ids, 1, greedy, 0.0f);
    SamplingParams sampled;  // also load the top-k sampling kernel
    step(ids, 1, sampled, 0.5f);
    reset();
    prof_.enabled = opt_.profile;  // warm-up steps are not part of the profile
}

GpuModel::~GpuModel() {
    for (void* p : {static_cast<void*>(d_ids_), static_cast<void*>(d_x_), static_cast<void*>(d_ln_),
                    static_cast<void*>(d_qkv_), static_cast<void*>(d_att_), static_cast<void*>(d_proj_),
                    static_cast<void*>(d_fc_), static_cast<void*>(d_logits_), static_cast<void*>(d_k_cache_),
                    static_cast<void*>(d_v_cache_), static_cast<void*>(d_scores_), static_cast<void*>(d_token_),
                    static_cast<void*>(d_k_half_), static_cast<void*>(d_v_half_)})
        cudaFree(p);
}

std::string GpuModel::name() const {
    return std::string("gpu(matmul=") + kernels::to_string(opt_.matmul) +
           ",attn=" + (opt_.fused_attention ? "fused" : "unfused") +
           ",epilogue=" + (fusing() ? "fused" : "separate") + (opt_.fp16_kv ? ",fp16" : opt_.fp16 ? ",fp16w" : "") + ")";
}

void GpuModel::linear(const char* name, float* out, const float* in, Weight W, const float* bias, int M, int K,
                      int N, kernels::Epilogue epi, float* tmp, Dumper* dumper, const std::string& pre,
                      const char* tmp_name) {
    using kernels::Epilogue;
    if (fusing() && epi != Epilogue::None) {  // the intermediate tensor (fc / attnproj / fcproj) is never materialized
        GpuProfiler::Scope s(prof_, name);
        if (opt_.fp16) kernels::linear_half(in, W.h, W.ld, bias, out, M, K, N, epi);
        else kernels::linear_fused(in, W.f, bias, out, M, K, N, epi, opt_.matmul);
        return;
    }
    float* dst = epi == Epilogue::BiasResidual ? tmp : out;
    {
        GpuProfiler::Scope s(prof_, name);
        if (opt_.fp16) kernels::linear_half(in, W.h, W.ld, nullptr, dst, M, K, N, Epilogue::None);
        else kernels::matmul(in, W.f, dst, M, K, N, opt_.matmul);
    }
    if (bias) {
        GpuProfiler::Scope s(prof_, "bias_add");
        kernels::bias_add(dst, bias, M, N);
    }
    if (tmp_name) dump(dumper, pre + tmp_name, dst, M, N);
    if (epi == Epilogue::BiasGelu) {
        GpuProfiler::Scope s(prof_, "gelu");
        kernels::gelu(out, static_cast<size_t>(M) * N);
    } else if (epi == Epilogue::BiasResidual) {
        GpuProfiler::Scope s(prof_, "residual_add");
        kernels::residual_add(out, tmp, static_cast<size_t>(M) * N);
    }
}

void GpuModel::dump(Dumper* dumper, const std::string& name, const float* d_ptr, int rows, int cols) {
    if (!dumper || !dumper->wants(name)) return;
    std::vector<float> h(static_cast<size_t>(rows) * cols);
    CUDA_CHECK(cudaMemcpy(h.data(), d_ptr, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    dumper->dump(name, h.data(), {rows, cols});
}

void GpuModel::forward(const int* ids, int T, Dumper* dumper, float* d_all_logits) {
    using kernels::Epilogue;
    const ModelConfig& c = w_.cfg;
    const ParamPtrs& p = w_.params;
    const int d = c.d_model, V = c.vocab_size;
    if (T <= 0 || pos_ + T > c.n_ctx) throw std::out_of_range("GpuModel::forward: sequence exceeds n_ctx");
    const size_t layer_cache = static_cast<size_t>(c.n_ctx) * d;
    auto norm = [&](float* out, const float* in, const float* w, const float* b, int rows) {
        GpuProfiler::Scope s(prof_, "layernorm");
        kernels::layernorm(out, in, w, b, rows, d, c.ln_eps);
    };

    CUDA_CHECK(cudaMemcpy(d_ids_, ids, T * sizeof(int), cudaMemcpyHostToDevice));
    {
        GpuProfiler::Scope s(prof_, "embedding");
        kernels::embedding(d_x_, d_ids_, T, pos_, p.wte, p.wpe, d);
    }
    dump(dumper, "emb", d_x_, T, d);

    for (int l = 0; l < c.n_layer; ++l) {
        const LayerParams& L = p.layers[l];
        const HalfLayer H = opt_.fp16 ? w_.half[l] : HalfLayer{};
        const std::string pre = "L" + std::to_string(l) + ".";
        // attention sub-block: x += proj(attn(ln_1(x)))
        norm(d_ln_, d_x_, L.ln1_w, L.ln1_b, T);
        dump(dumper, pre + "ln1", d_ln_, T, d);
        linear("linear qkv", d_qkv_, d_ln_, {L.attn_w, H.attn_w, 3 * d}, L.attn_b, T, d, 3 * d, Epilogue::Bias, nullptr);
        dump(dumper, pre + "qkv", d_qkv_, T, 3 * d);
        {
            GpuProfiler::Scope s(prof_, "attention");
            float *kc = d_k_cache_ + l * layer_cache, *vc = d_v_cache_ + l * layer_cache;
            if (opt_.fp16_kv)
                kernels::attention_fused(d_att_, d_qkv_, d_k_half_ + l * layer_cache, d_v_half_ + l * layer_cache, T, pos_,
                                         c.n_head, c.head_dim(), c.n_ctx);
            else if (opt_.fused_attention)
                kernels::attention_fused(d_att_, d_qkv_, kc, vc, T, pos_, c.n_head, c.head_dim(), c.n_ctx);
            else
                kernels::attention(d_att_, d_qkv_, kc, vc, d_scores_, T, pos_, c.n_head, c.head_dim(), c.n_ctx);
        }
        dump(dumper, pre + "attn", d_att_, T, d);
        linear("linear attnproj", d_x_, d_att_, {L.attnproj_w, H.attnproj_w, d}, L.attnproj_b, T, d, d, Epilogue::BiasResidual, d_proj_,
               dumper, pre, "attnproj");
        dump(dumper, pre + "res1", d_x_, T, d);
        // MLP sub-block: x += proj(gelu(fc(ln_2(x))))
        norm(d_ln_, d_x_, L.ln2_w, L.ln2_b, T);
        dump(dumper, pre + "ln2", d_ln_, T, d);
        linear("linear fc", d_fc_, d_ln_, {L.fc_w, H.fc_w, 4 * d}, L.fc_b, T, d, 4 * d, Epilogue::BiasGelu, nullptr, dumper, pre, "fc");
        dump(dumper, pre + "gelu", d_fc_, T, 4 * d);
        linear("linear fcproj", d_x_, d_fc_, {L.fcproj_w, H.fcproj_w, d}, L.fcproj_b, T, 4 * d, d, Epilogue::BiasResidual, d_proj_,
               dumper, pre, "fcproj");
        dump(dumper, pre + "out", d_x_, T, d);
    }

    // final LayerNorm + tied LM head (wte^T built at load time, decision D2)
    const int rows = d_all_logits ? T : 1;
    float* logits = d_all_logits ? d_all_logits : d_logits_;
    norm(d_ln_, d_x_ + static_cast<size_t>(T - rows) * d, p.lnf_w, p.lnf_b, rows);
    linear("lm_head", logits, d_ln_, {w_.d_wte_t, w_.half_lm_head, w_.lm_ld}, nullptr, rows, d, V, Epilogue::None, nullptr);
    if (d_all_logits) {
        dump(dumper, "lnf", d_ln_, T, d);
        dump(dumper, "logits", logits, T, V);
        CUDA_CHECK(cudaMemcpy(d_logits_, logits + static_cast<size_t>(T - 1) * V, V * sizeof(float),
                              cudaMemcpyDeviceToDevice));
    }
    if (dumper) CUDA_CHECK(cudaDeviceSynchronize());  // generation syncs on the sampled-token copy instead
    pos_ += T;
}

// One generation step (F6): T > 1 = prefill of the prompt (GEMM path), T == 1 = decode (GEMV path).
// Everything stays on the GPU except the ids going in and the single sampled token id coming out.
int GpuModel::step(const int* ids, int T, const SamplingParams& sp, float u) {
    forward(ids, T, nullptr, nullptr);
    {
        GpuProfiler::Scope s(prof_, "sampling");
        kernels::sample(d_logits_, w_.cfg.vocab_size, sp, u, d_token_);
    }
    int token = -1;
    CUDA_CHECK(cudaMemcpy(&token, d_token_, sizeof(int), cudaMemcpyDeviceToHost));  // also the sync point
    prof_.collect(T == 1);
    return token;
}

void GpuModel::dump_forward(const int* ids, int T, Dumper& dumper) {
    reset();
    float* d_all = nullptr;
    CUDA_CHECK(cudaMalloc(&d_all, static_cast<size_t>(T) * w_.cfg.vocab_size * sizeof(float)));
    forward(ids, T, &dumper, d_all);
    CUDA_CHECK(cudaFree(d_all));
}

}  // namespace gpt2
