// Owner: Syed Farhan Ali (F9) — tests Shayan's F7 sampling kernels
// GPU sampler vs CPU reference sampler on identical logits and identical uniforms: the chosen token must be the
// same in every trial (greedy, temperature, top-k, full vocabulary, heavy ties).
#include <cstdio>
#include <random>
#include <vector>

#include "common/cuda_check.h"
#include "common/rng.h"
#include "cpu/cpu_sampler.h"
#include "kernels/sampling.h"

using namespace gpt2;

int main() {
    const int V = 50257;
    std::mt19937 gen(2026);
    Rng rng(99);
    cpu::Sampler cpu_sampler;
    float* d_logits;
    int* d_out;
    CUDA_CHECK(cudaMalloc(&d_logits, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));

    struct Config { bool greedy; float temp; int top_k; const char* what; };
    const Config configs[] = {
        {true, 1.0f, 0, "greedy"},        {false, 1.0f, 40, "T=1.0 top-k 40"}, {false, 0.7f, 40, "T=0.7 top-k 40"},
        {false, 1.5f, 1, "top-k 1"},      {false, 1.0f, 1000, "top-k 1000"},  {false, 0.8f, 0, "T=0.8 full vocab"},
        {false, 1.0f, V, "top-k = V"},    {false, 2.0f, 5, "T=2.0 top-k 5"},
    };
    const int kTrials = 400;
    int total_mismatch = 0, total = 0;
    for (const auto& cfg : configs) {
        SamplingParams p;
        p.greedy = cfg.greedy;
        p.temperature = cfg.temp;
        p.top_k = cfg.top_k;
        int mismatch = 0;
        for (int t = 0; t < kTrials; ++t) {
            // GPT-2-like logits: mostly N(-5, 3), a few large values; every 4th trial is quantized to force ties
            std::normal_distribution<float> nd(-5.0f, 3.0f);
            std::vector<float> logits(V);
            for (auto& x : logits) x = nd(gen);
            for (int j = 0; j < 20; ++j) logits[gen() % V] = 8.0f + (gen() % 1000) * 0.01f;
            if (t % 4 == 0)
                for (auto& x : logits) x = static_cast<float>(static_cast<int>(x * 2.0f)) * 0.5f;  // many exact ties
            const float u = rng.uniform();

            const int ref = cpu_sampler.sample(logits.data(), V, p, u);
            CUDA_CHECK(cudaMemcpy(d_logits, logits.data(), V * sizeof(float), cudaMemcpyHostToDevice));
            kernels::sample(d_logits, V, p, u, d_out);
            int got = -1;
            CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(int), cudaMemcpyDeviceToHost));
            if (got != ref && ++mismatch <= 3)
                std::printf("    mismatch (%s, trial %d, u=%.7f): cpu %d (logit %.4f) gpu %d (logit %.4f)\n", cfg.what, t,
                            u, ref, logits[ref], got, got >= 0 && got < V ? logits[got] : 0.0f);
        }
        std::printf("  %-20s %d/%d identical %s\n", cfg.what, kTrials - mismatch, kTrials, mismatch ? "FAIL" : "ok");
        total_mismatch += mismatch;
        total += kTrials;
    }
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("%d/%d samples identical -> %s\n", total - total_mismatch, total, total_mismatch ? "FAIL" : "PASS");
    return total_mismatch ? 1 : 0;
}
