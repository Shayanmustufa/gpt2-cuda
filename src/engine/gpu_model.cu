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
    CUDA_CHECK(cudaMalloc(&d_k_cache_, cache * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v_cache_, cache * sizeof(float)));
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
}

GpuModel::~GpuModel() {
    for (void* p : {static_cast<void*>(d_ids_), static_cast<void*>(d_x_), static_cast<void*>(d_ln_),
                    static_cast<void*>(d_qkv_), static_cast<void*>(d_att_), static_cast<void*>(d_proj_),
                    static_cast<void*>(d_fc_), static_cast<void*>(d_logits_), static_cast<void*>(d_k_cache_),
                    static_cast<void*>(d_v_cache_), static_cast<void*>(d_scores_), static_cast<void*>(d_token_)})
        cudaFree(p);
}

std::string GpuModel::name() const { return std::string("gpu(matmul=") + kernels::to_string(opt_.matmul) + ")"; }

void GpuModel::linear(float* out, const float* in, const float* W, const float* bias, int M, int K, int N) {
    kernels::matmul(in, W, out, M, K, N, opt_.matmul);
    if (bias) kernels::bias_add(out, bias, M, N);
}

void GpuModel::dump(Dumper* dumper, const std::string& name, const float* d_ptr, int rows, int cols) {
    if (!dumper) return;
    std::vector<float> h(static_cast<size_t>(rows) * cols);
    CUDA_CHECK(cudaMemcpy(h.data(), d_ptr, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    dumper->dump(name, h.data(), {rows, cols});
}

void GpuModel::forward(const int* ids, int T, Dumper* dumper, float* d_all_logits) {
    const ModelConfig& c = w_.cfg;
    const ParamPtrs& p = w_.params;
    const int d = c.d_model, V = c.vocab_size;
    if (T <= 0 || pos_ + T > c.n_ctx) throw std::out_of_range("GpuModel::forward: sequence exceeds n_ctx");
    const size_t layer_cache = static_cast<size_t>(c.n_ctx) * d;

    CUDA_CHECK(cudaMemcpy(d_ids_, ids, T * sizeof(int), cudaMemcpyHostToDevice));
    kernels::embedding(d_x_, d_ids_, T, pos_, p.wte, p.wpe, d);
    dump(dumper, "emb", d_x_, T, d);

    for (int l = 0; l < c.n_layer; ++l) {
        const LayerParams& L = p.layers[l];
        const std::string pre = "L" + std::to_string(l) + ".";
        // attention sub-block
        kernels::layernorm(d_ln_, d_x_, L.ln1_w, L.ln1_b, T, d, c.ln_eps);
        dump(dumper, pre + "ln1", d_ln_, T, d);
        linear(d_qkv_, d_ln_, L.attn_w, L.attn_b, T, d, 3 * d);
        dump(dumper, pre + "qkv", d_qkv_, T, 3 * d);
        kernels::attention(d_att_, d_qkv_, d_k_cache_ + l * layer_cache, d_v_cache_ + l * layer_cache, d_scores_, T,
                           pos_, c.n_head, c.head_dim(), c.n_ctx);
        dump(dumper, pre + "attn", d_att_, T, d);
        linear(d_proj_, d_att_, L.attnproj_w, L.attnproj_b, T, d, d);
        dump(dumper, pre + "attnproj", d_proj_, T, d);
        kernels::residual_add(d_x_, d_proj_, static_cast<size_t>(T) * d);
        dump(dumper, pre + "res1", d_x_, T, d);
        // MLP sub-block
        kernels::layernorm(d_ln_, d_x_, L.ln2_w, L.ln2_b, T, d, c.ln_eps);
        dump(dumper, pre + "ln2", d_ln_, T, d);
        linear(d_fc_, d_ln_, L.fc_w, L.fc_b, T, d, 4 * d);
        dump(dumper, pre + "fc", d_fc_, T, 4 * d);
        kernels::gelu(d_fc_, static_cast<size_t>(T) * 4 * d);
        dump(dumper, pre + "gelu", d_fc_, T, 4 * d);
        linear(d_proj_, d_fc_, L.fcproj_w, L.fcproj_b, T, 4 * d, d);
        dump(dumper, pre + "fcproj", d_proj_, T, d);
        kernels::residual_add(d_x_, d_proj_, static_cast<size_t>(T) * d);
        dump(dumper, pre + "out", d_x_, T, d);
    }

    // final LayerNorm + tied LM head (wte^T built at load time, decision D2)
    if (d_all_logits) {
        kernels::layernorm(d_ln_, d_x_, p.lnf_w, p.lnf_b, T, d, c.ln_eps);
        dump(dumper, "lnf", d_ln_, T, d);
        linear(d_all_logits, d_ln_, w_.d_wte_t, nullptr, T, d, V);
        dump(dumper, "logits", d_all_logits, T, V);
        CUDA_CHECK(cudaMemcpy(d_logits_, d_all_logits + static_cast<size_t>(T - 1) * V, V * sizeof(float),
                              cudaMemcpyDeviceToDevice));
    } else {
        kernels::layernorm(d_ln_, d_x_ + static_cast<size_t>(T - 1) * d, p.lnf_w, p.lnf_b, 1, d, c.ln_eps);
        linear(d_logits_, d_ln_, w_.d_wte_t, nullptr, 1, d, V);
    }
    if (dumper) CUDA_CHECK(cudaDeviceSynchronize());  // generation syncs on the sampled-token copy instead
    pos_ += T;
}

// One generation step (F6): T > 1 = prefill of the prompt (GEMM path), T == 1 = decode (GEMV path).
// Everything stays on the GPU except the ids going in and the single sampled token id coming out.
int GpuModel::step(const int* ids, int T, const SamplingParams& sp, float u) {
    forward(ids, T, nullptr, nullptr);
    kernels::sample(d_logits_, w_.cfg.vocab_size, sp, u, d_token_);
    int token = -1;
    CUDA_CHECK(cudaMemcpy(&token, d_token_, sizeof(int), cudaMemcpyDeviceToHost));  // also the sync point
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
