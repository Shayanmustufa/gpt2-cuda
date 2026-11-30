// Owner: all members (F10)
// Kernel micro-benchmark: every implementation of every kernel on real GPT-2 shapes.
// Timing: CUDA events around a batch of kReps back-to-back launches (amortizes launch latency and keeps the GPU
// busy like real inference), 3 warm-up + 15 timed batches, median batch / kReps reported.
// L2 effect: the RTX 4000 Ada has a 40 MB L2. In real decoding every layer reads DIFFERENT weights (0.5-6.5 GB in
// total), so weights always come from DRAM. To reproduce that, the weight operand rotates over enough copies
// (>= 160 MB in total) that each launch misses in L2. Without this, small GEMVs "reach" >1 TB/s from L2.
// GEMM: GFLOP/s (2*M*K*N). GEMV: effective GB/s (weights read once) vs the measured ~302 GB/s DRAM bandwidth.
// Prints Markdown tables (pasted into docs/07-results-log.md).
#include <algorithm>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

#include "common/cuda_check.h"
#include "kernels/attention.h"
#include "kernels/layernorm.h"
#include "kernels/matmul.h"

using namespace gpt2;
using kernels::MatmulImpl;

namespace {

float* dev_random(size_t n, unsigned seed) {
    std::vector<float> h(n);
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (auto& x : h) x = d(g);
    float* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    return p;
}

constexpr int kReps = 20;

// launch(i): the i-th launch of a batch (use i to pick the rotating weight copy)
double median_us(const std::function<void(int)>& launch, int warmup = 3, int iters = 15) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    int k = 0;
    for (int i = 0; i < warmup * kReps; ++i) launch(k++);
    std::vector<float> t(iters);
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(a));
        for (int r = 0; r < kReps; ++r) launch(k++);
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&t[i], a, b));
    }
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    std::sort(t.begin(), t.end());
    return t[iters / 2] * 1000.0 / kReps;
}

// Enough copies of a weight matrix that cycling through them defeats the 40 MB L2 cache.
struct Rotating {
    std::vector<float*> bufs;
    Rotating(size_t n, unsigned seed) {
        const double bytes = static_cast<double>(n) * sizeof(float);
        const int copies = std::max(1, std::min(64, static_cast<int>(160e6 / bytes + 0.999)));
        for (int c = 0; c < copies; ++c) bufs.push_back(dev_random(n, seed + c));
    }
    ~Rotating() { for (float* p : bufs) cudaFree(p); }
    float* operator[](int i) const { return bufs[static_cast<size_t>(i) % bufs.size()]; }
};

const MatmulImpl kImpls[] = {MatmulImpl::Naive, MatmulImpl::Tiled, MatmulImpl::TiledReg, MatmulImpl::Cublas};

void bench_gemm() {
    struct S { int M, K, N; const char* what; };
    const S shapes[] = {
        {256, 768, 2304, "Small qkv, T=256"}, {256, 768, 768, "Small attn-proj, T=256"},
        {256, 768, 3072, "Small fc, T=256"},  {256, 3072, 768, "Small fc-proj, T=256"},
        {1024, 768, 3072, "Small fc, T=1024"}, {256, 1600, 6400, "XL fc, T=256"},
        {256, 768, 50257, "Small LM head, T=256 (dump mode)"},
    };
    std::printf("\n### GEMM (prefill) — median time, GFLOP/s\n\n");
    std::printf("| Shape (MxKxN) | naive | tiled 32x32 | tiled_reg 64x64/4x4 | cuBLAS | tiled_reg vs naive | tiled_reg / cuBLAS |\n");
    std::printf("|---|---|---|---|---|---|---|\n");
    for (const auto& s : shapes) {
        float *A = dev_random(static_cast<size_t>(s.M) * s.K, 1), *C;
        Rotating B(static_cast<size_t>(s.K) * s.N, 2);
        CUDA_CHECK(cudaMalloc(&C, static_cast<size_t>(s.M) * s.N * sizeof(float)));
        double us[4];
        for (int i = 0; i < 4; ++i) us[i] = median_us([&](int r) { kernels::matmul(A, B[r], C, s.M, s.K, s.N, kImpls[i]); });
        const double gflop = 2.0 * s.M * s.K * s.N / 1e9;
        std::printf("| %s (%dx%dx%d) |", s.what, s.M, s.K, s.N);
        for (double u : us) std::printf(" %.0f us / %.0f |", u, gflop / (u * 1e-6));
        std::printf(" %.1fx | %.0f%% |\n", us[0] / us[2], 100.0 * us[3] / us[2]);
        CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(C));
    }
}

void bench_gemv() {
    struct S { int K, N; const char* what; };
    const S shapes[] = {
        {768, 2304, "Small qkv"}, {768, 768, "Small attn-proj"}, {768, 3072, "Small fc"}, {3072, 768, "Small fc-proj"},
        {768, 50257, "Small LM head"}, {1600, 6400, "XL fc"}, {6400, 1600, "XL fc-proj"}, {1600, 50257, "XL LM head"},
    };
    std::printf("\n### GEMV (decode, M=1) — median time, effective bandwidth (weights read once)\n\n");
    std::printf("| Shape (KxN) | weights | naive | split-K | cuBLAS | split-K vs naive |\n|---|---|---|---|---|---|\n");
    const MatmulImpl gemv_impls[] = {MatmulImpl::Naive, MatmulImpl::TiledReg, MatmulImpl::Cublas};
    for (const auto& s : shapes) {
        float *x = dev_random(s.K, 3), *y;
        Rotating W(static_cast<size_t>(s.K) * s.N, 4);
        CUDA_CHECK(cudaMalloc(&y, s.N * sizeof(float)));
        const double mb = static_cast<double>(s.K) * s.N * 4 / 1e6;
        double us[3];
        for (int i = 0; i < 3; ++i) us[i] = median_us([&](int r) { kernels::matmul(x, W[r], y, 1, s.K, s.N, gemv_impls[i]); });
        std::printf("| %s (%dx%d) | %.1f MB |", s.what, s.K, s.N, mb);
        for (double u : us) std::printf(" %.1f us / %.0f GB/s |", u, mb / 1e3 / (u * 1e-6));
        std::printf(" %.1fx |\n", us[0] / us[1]);
        CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(y));
    }
}

void bench_layernorm() {
    struct S { int T, d; };
    const S shapes[] = {{1, 768}, {256, 768}, {1024, 768}, {1, 1600}, {256, 1600}, {1024, 1600}};
    std::printf("\n### LayerNorm — shared-memory tree vs warp shuffle (+ row cached in smem)\n\n");
    std::printf("| T x d | tree | warp | speedup |\n|---|---|---|---|\n");
    for (const auto& s : shapes) {
        const size_t n = static_cast<size_t>(s.T) * s.d;
        float *in = dev_random(n, 5), *w = dev_random(s.d, 6), *b = dev_random(s.d, 7), *out;
        CUDA_CHECK(cudaMalloc(&out, n * sizeof(float)));
        const double t0 = median_us([&](int) { kernels::layernorm(out, in, w, b, s.T, s.d, 1e-5f, 0, kernels::ReduceImpl::Tree); });
        const double t1 = median_us([&](int) { kernels::layernorm(out, in, w, b, s.T, s.d, 1e-5f, 0, kernels::ReduceImpl::Warp); });
        std::printf("| %d x %d | %.1f us | %.1f us | %.2fx |\n", s.T, s.d, t0, t1, t0 / t1);
        CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(w)); CUDA_CHECK(cudaFree(b)); CUDA_CHECK(cudaFree(out));
    }
}

void bench_attention() {
    struct S { int T, pos0, H; const char* what; };
    const S shapes[] = {{256, 0, 12, "prefill T=256 (Small)"}, {1024, 0, 12, "prefill T=1024 (Small)"},
                        {1, 512, 12, "decode at pos 512 (Small)"}, {256, 0, 25, "prefill T=256 (XL)"},
                        {1, 512, 25, "decode at pos 512 (XL)"}};
    const int hd = 64, n_ctx = 1024;
    std::printf("\n### Attention (4 kernels) — softmax with tree vs warp-shuffle reductions\n\n");
    std::printf("| Case | tree | warp | speedup |\n|---|---|---|---|\n");
    for (const auto& s : shapes) {
        const int d = s.H * hd;
        float* qkv = dev_random(static_cast<size_t>(s.T) * 3 * d, 8);
        float* kc = dev_random(static_cast<size_t>(s.H) * n_ctx * hd, 9);
        float* vc = dev_random(static_cast<size_t>(s.H) * n_ctx * hd, 10);
        float *out, *sc;
        CUDA_CHECK(cudaMalloc(&out, static_cast<size_t>(s.T) * d * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&sc, kernels::attention_scratch_floats(s.H, s.T, s.pos0) * sizeof(float)));
        const double t0 = median_us([&](int) { kernels::attention(out, qkv, kc, vc, sc, s.T, s.pos0, s.H, hd, n_ctx, 0, kernels::ReduceImpl::Tree); });
        const double t1 = median_us([&](int) { kernels::attention(out, qkv, kc, vc, sc, s.T, s.pos0, s.H, hd, n_ctx, 0, kernels::ReduceImpl::Warp); });
        std::printf("| %s | %.1f us | %.1f us | %.2fx |\n", s.what, t0, t1, t0 / t1);
        for (float* p : {qkv, kc, vc, out, sc}) CUDA_CHECK(cudaFree(p));
    }
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("## Kernel micro-benchmarks — %s (median of 15 batches x %d launches, weights L2-cold)\n", prop.name,
                kReps);
    bench_gemm();
    bench_gemv();
    bench_layernorm();
    bench_attention();
    return 0;
}
