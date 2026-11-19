// Owner: Shayan Mustafa (F7)
#include "cpu/cpu_sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace gpt2::cpu {

int argmax(const float* logits, int V) {
    int best = 0;
    for (int v = 1; v < V; ++v)
        if (logits[v] > logits[best]) best = v;
    return best;
}

int Sampler::sample(const float* logits, int V, const SamplingParams& p, float u) {
    if (p.greedy || p.temperature <= 0.0f) return argmax(logits, V);

    // 1) candidate set: exactly k tokens ranked by (logit desc, id asc), or the whole vocabulary
    const int k = (p.top_k <= 0 || p.top_k >= V) ? V : p.top_k;
    idx_.resize(V);
    std::iota(idx_.begin(), idx_.end(), 0);
    if (k < V) {
        auto better = [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
        std::nth_element(idx_.begin(), idx_.begin() + (k - 1), idx_.end(), better);
        idx_.resize(k);
        std::sort(idx_.begin(), idx_.end());  // inverse-CDF walk is in ascending token id order
    }

    // 2) softmax with temperature over the candidates (max subtracted for stability)
    float mx = logits[idx_[0]];
    for (int id : idx_) mx = std::max(mx, logits[id]);
    const float inv_t = 1.0f / p.temperature;
    w_.resize(idx_.size());
    double total = 0.0;
    for (size_t i = 0; i < idx_.size(); ++i) {
        w_[i] = std::exp((logits[idx_[i]] - mx) * inv_t);
        total += w_[i];
    }

    // 3) inverse CDF with the host-provided uniform
    const double target = static_cast<double>(u) * total;
    double cum = 0.0;
    for (size_t i = 0; i < idx_.size(); ++i) {
        cum += w_[i];
        if (cum > target) return idx_[i];
    }
    return idx_.back();  // u*total rounding at the very end
}

}  // namespace gpt2::cpu
