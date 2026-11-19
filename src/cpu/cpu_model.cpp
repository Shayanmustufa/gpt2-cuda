// Owner: Shayan Mustafa (F8)
#include "cpu/cpu_model.h"

#include <algorithm>
#include <stdexcept>

#include "cpu/cpu_ops.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gpt2::cpu {

CpuModel::CpuModel(const HostWeights& w) : cfg_(w.cfg), p_(w.params) {
    const size_t C = cfg_.n_ctx, d = cfg_.d_model, H = cfg_.n_head, L = cfg_.n_layer;
    x_.resize(C * d);
    ln_.resize(C * d);
    qkv_.resize(C * 3 * d);
    att_.resize(C * d);
    proj_.resize(C * d);
    fc_.resize(C * 4 * d);
    scores_.resize(C * H * C);
    logits_.resize(cfg_.vocab_size);
    k_cache_.resize(L * C * d);  // = L * H * C * head_dim
    v_cache_.resize(L * C * d);
}

std::string CpuModel::name() const {
#ifdef _OPENMP
    return "cpu-openmp(" + std::to_string(omp_get_max_threads()) + " threads)";
#else
    return "cpu-serial";
#endif
}

const float* CpuModel::forward(const int* ids, int T, Dumper* dumper, float* all_logits) {
    const ModelConfig& c = cfg_;
    const int d = c.d_model;
    if (T <= 0 || pos_ + T > c.n_ctx) throw std::out_of_range("CpuModel::forward: sequence exceeds n_ctx");
    const size_t layer_cache = static_cast<size_t>(c.n_ctx) * d;
    auto dump = [&](const std::string& name, const std::vector<float>& buf, int cols) {
        if (dumper) dumper->dump(name, buf.data(), {T, cols});
    };

    embedding(x_.data(), ids, T, pos_, p_.wte, p_.wpe, d);
    dump("emb", x_, d);

    for (int l = 0; l < c.n_layer; ++l) {
        const LayerParams& L = p_.layers[l];
        const std::string pre = "L" + std::to_string(l) + ".";
        // --- attention sub-block: x = x + proj(attn(ln_1(x)))
        layernorm(ln_.data(), x_.data(), L.ln1_w, L.ln1_b, T, d, c.ln_eps);
        dump(pre + "ln1", ln_, d);
        matmul(qkv_.data(), ln_.data(), L.attn_w, L.attn_b, T, d, 3 * d);
        dump(pre + "qkv", qkv_, 3 * d);
        attention(att_.data(), qkv_.data(), k_cache_.data() + l * layer_cache, v_cache_.data() + l * layer_cache,
                  scores_.data(), T, pos_, c.n_head, c.head_dim(), c.n_ctx);
        dump(pre + "attn", att_, d);
        matmul(proj_.data(), att_.data(), L.attnproj_w, L.attnproj_b, T, d, d);
        dump(pre + "attnproj", proj_, d);
        add_inplace(x_.data(), proj_.data(), static_cast<size_t>(T) * d);
        dump(pre + "res1", x_, d);
        // --- MLP sub-block: x = x + proj(gelu(fc(ln_2(x))))
        layernorm(ln_.data(), x_.data(), L.ln2_w, L.ln2_b, T, d, c.ln_eps);
        dump(pre + "ln2", ln_, d);
        matmul(fc_.data(), ln_.data(), L.fc_w, L.fc_b, T, d, 4 * d);
        dump(pre + "fc", fc_, 4 * d);
        gelu(fc_.data(), static_cast<size_t>(T) * 4 * d);
        dump(pre + "gelu", fc_, 4 * d);
        matmul(proj_.data(), fc_.data(), L.fcproj_w, L.fcproj_b, T, 4 * d, d);
        dump(pre + "fcproj", proj_, d);
        add_inplace(x_.data(), proj_.data(), static_cast<size_t>(T) * d);
        dump(pre + "out", x_, d);
    }

    const int V = c.vocab_size;
    if (all_logits) {  // verification: final LayerNorm + LM head for every position
        layernorm(ln_.data(), x_.data(), p_.lnf_w, p_.lnf_b, T, d, c.ln_eps);
        dump("lnf", ln_, d);
        lm_head(all_logits, ln_.data(), p_.wte, T, d, V);
        if (dumper) dumper->dump("logits", all_logits, {T, V});
        std::copy(all_logits + static_cast<size_t>(T - 1) * V, all_logits + static_cast<size_t>(T) * V, logits_.begin());
    } else {  // generation: only the last position's logits are needed (decision D4)
        const float* last = x_.data() + static_cast<size_t>(T - 1) * d;
        layernorm(ln_.data(), last, p_.lnf_w, p_.lnf_b, 1, d, c.ln_eps);
        lm_head(logits_.data(), ln_.data(), p_.wte, 1, d, V);
    }
    pos_ += T;
    return logits_.data();
}

int CpuModel::step(const int* ids, int T, const SamplingParams& sp, float u) {
    const float* logits = forward(ids, T);
    return sampler_.sample(logits, cfg_.vocab_size, sp, u);
}

void CpuModel::dump_forward(const int* ids, int T, Dumper& dumper) {
    reset();
    std::vector<float> all(static_cast<size_t>(T) * cfg_.vocab_size);
    forward(ids, T, &dumper, all.data());
}

}  // namespace gpt2::cpu
