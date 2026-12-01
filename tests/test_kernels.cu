// Owner: Syed Farhan Ali (F9) — tests kernels of Saad (F3) and Shayan (F4)
// Unit tests: every GPU kernel vs the CPU reference implementation (src/cpu/cpu_ops.cpp) on random inputs.
// Tolerances (decision Q10): element-wise atol 1e-5 / rtol 1.3e-6; matmul & reductions atol 1e-4 / rtol 1e-4.
// Shapes: real GPT-2 shapes (Small + XL widths) plus odd sizes that are not multiples of the block sizes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "common/cuda_check.h"
#include "cpu/cpu_ops.h"
#include "kernels/attention.h"
#include "kernels/elementwise.h"
#include "kernels/half.h"
#include "kernels/layernorm.h"
#include "kernels/matmul.h"

namespace {

using namespace gpt2;

std::mt19937 g_rng(1234);
int g_failures = 0, g_tests = 0;

std::vector<float> random_vec(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(g_rng);
    return v;
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) { CUDA_CHECK(cudaMalloc(&p, count * sizeof(T))); }
    explicit DevBuf(const std::vector<T>& h) : DevBuf(h.size()) {
        CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DevBuf() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

void check(const std::string& name, const std::vector<float>& gpu, const std::vector<float>& ref, double atol,
           double rtol) {
    ++g_tests;
    double max_abs = 0, worst = 0;
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs(static_cast<double>(gpu[i]) - ref[i]);
        const double allowance = atol + rtol * std::fabs(ref[i]);
        const double ratio = allowance > 0 ? err / allowance
                                           : (err == 0 ? 0.0 : std::numeric_limits<double>::infinity());  // exact
        max_abs = std::max(max_abs, err);
        worst = std::max(worst, ratio);
        if (!(ratio <= 1.0)) ++bad;  // also catches NaN
    }
    const bool ok = bad == 0 && gpu.size() == ref.size();
    if (!ok) ++g_failures;
    std::printf("  %-46s max_abs %.2e  ratio %6.3f  %s\n", name.c_str(), max_abs, worst, ok ? "ok" : "FAIL");
}

constexpr double kEwAtol = 1e-5, kEwRtol = 1.3e-6;  // element-wise
constexpr double kRdAtol = 1e-4, kRdRtol = 1e-4;    // reductions / matmul

void test_embedding() {
    const int V = 1000, C = 1024, d = 768, T = 37, pos0 = 11;
    auto wte = random_vec(static_cast<size_t>(V) * d), wpe = random_vec(static_cast<size_t>(C) * d);
    std::vector<int> ids(T);
    std::uniform_int_distribution<int> tok(0, V - 1);
    for (auto& i : ids) i = tok(g_rng);
    std::vector<float> ref(static_cast<size_t>(T) * d);
    cpu::embedding(ref.data(), ids.data(), T, pos0, wte.data(), wpe.data(), d);
    DevBuf<float> dwte(wte), dwpe(wpe), out(ref.size());
    DevBuf<int> dids(ids);
    kernels::embedding(out.p, dids.p, T, pos0, dwte.p, dwpe.p, d);
    check("embedding T=37 d=768 pos0=11", out.host(), ref, kEwAtol, kEwRtol);
}

void test_bias_residual_gelu() {
    for (auto [M, N] : {std::pair{253, 2304}, std::pair{1, 768}, std::pair{17, 100}}) {
        auto x = random_vec(static_cast<size_t>(M) * N), bias = random_vec(N);
        std::vector<float> ref = x;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) ref[static_cast<size_t>(m) * N + n] += bias[n];
        DevBuf<float> dx(x), db(bias);
        kernels::bias_add(dx.p, db.p, M, N);
        check("bias_add " + std::to_string(M) + "x" + std::to_string(N), dx.host(), ref, kEwAtol, kEwRtol);
    }
    {
        const size_t n = 253 * 768 + 5;
        auto x = random_vec(n, -50, 50), y = random_vec(n);
        std::vector<float> ref = x;
        cpu::add_inplace(ref.data(), y.data(), n);
        DevBuf<float> dx(x), dy(y);
        kernels::residual_add(dx.p, dy.p, n);
        check("residual_add n=194309", dx.host(), ref, kEwAtol, kEwRtol);
    }
    {
        const size_t n = 253 * 3072;
        auto x = random_vec(n, -8, 8);
        x[0] = 30.f; x[1] = -30.f; x[2] = 0.f; x[3] = 1e-3f;  // saturated tails and tiny inputs
        std::vector<float> ref = x;
        cpu::gelu(ref.data(), n);
        DevBuf<float> dx(x);
        kernels::gelu(dx.p, n);
        check("gelu n=777216 range [-8,8]", dx.host(), ref, kEwAtol, kEwRtol);
    }
}

void test_layernorm() {
    for (auto [T, d] : {std::pair{253, 768}, std::pair{1, 768}, std::pair{64, 1600}, std::pair{5, 100}}) {
        auto x = random_vec(static_cast<size_t>(T) * d, -2, 2);
        // GPT-2's residual stream has a few huge channels: imitate them (stress for the variance pass)
        for (int t = 0; t < T; ++t) {
            x[static_cast<size_t>(t) * d + 7] *= 300.0f;
            x[static_cast<size_t>(t) * d + d / 2] += 1000.0f;
        }
        auto w = random_vec(d, 0.5f, 1.5f), b = random_vec(d);
        std::vector<float> ref(x.size());
        cpu::layernorm(ref.data(), x.data(), w.data(), b.data(), T, d, 1e-5f);
        DevBuf<float> dx(x), dw(w), dbias(b), out(x.size());
        for (auto impl : {kernels::ReduceImpl::Tree, kernels::ReduceImpl::Warp}) {
            kernels::layernorm(out.p, dx.p, dw.p, dbias.p, T, d, 1e-5f, 0, impl);
            check(std::string("layernorm[") + (impl == kernels::ReduceImpl::Warp ? "warp" : "tree") + "] T=" +
                      std::to_string(T) + " d=" + std::to_string(d),
                  out.host(), ref, kRdAtol, kRdRtol);
        }
    }
}

const kernels::MatmulImpl kAllImpls[] = {kernels::MatmulImpl::Naive, kernels::MatmulImpl::Tiled,
                                         kernels::MatmulImpl::TiledReg, kernels::MatmulImpl::TiledRegK,
                                         kernels::MatmulImpl::Cublas};

void test_matmul() {
    struct Shape { int M, K, N; const char* what; };
    const Shape shapes[] = {
        {253, 768, 2304, "qkv proj (Small)"},  {253, 768, 768, "attn proj (Small)"},
        {64, 768, 3072, "fc (Small)"},         {64, 3072, 768, "fc proj (Small)"},
        {8, 768, 50257, "LM head (Small)"},    {16, 1600, 4800, "qkv proj (XL)"},
        {17, 100, 33, "odd sizes"},            {2, 5, 1, "tiny"},
        {65, 67, 129, "just over tile sizes"},
    };
    for (const auto& s : shapes) {
        auto A = random_vec(static_cast<size_t>(s.M) * s.K), B = random_vec(static_cast<size_t>(s.K) * s.N);
        std::vector<float> ref(static_cast<size_t>(s.M) * s.N);
        cpu::matmul(ref.data(), A.data(), B.data(), nullptr, s.M, s.K, s.N);
        DevBuf<float> dA(A), dB(B), dC(ref.size());
        for (auto impl : kAllImpls) {
            CUDA_CHECK(cudaMemset(dC.p, 0xFF, dC.n * sizeof(float)));  // NaN-fill: catches unwritten outputs
            kernels::matmul(dA.p, dB.p, dC.p, s.M, s.K, s.N, impl);
            char name[96];
            std::snprintf(name, sizeof name, "gemm[%s] %dx%dx%d %s", kernels::to_string(impl), s.M, s.K, s.N, s.what);
            check(name, dC.host(), ref, kRdAtol, kRdRtol);
        }
    }
}

void test_gemv() {
    struct Shape { int K, N; const char* what; };
    const Shape shapes[] = {{768, 2304, "qkv (Small)"},      {3072, 768, "fc proj (Small)"},
                            {768, 768, "attn proj (Small)"}, {768, 50257, "LM head (Small)"},
                            {1600, 6400, "fc (XL)"},         {6400, 1600, "fc proj (XL)"},
                            {100, 33, "odd"},                {7, 4, "K < warps"}};
    for (const auto& s : shapes) {
        auto x = random_vec(s.K), W = random_vec(static_cast<size_t>(s.K) * s.N);
        std::vector<float> ref(s.N);
        cpu::matmul(ref.data(), x.data(), W.data(), nullptr, 1, s.K, s.N);
        DevBuf<float> dx(x), dW(W), dy(s.N);
        for (auto impl : kAllImpls) {  // dispatcher: M == 1 -> naive / split-K / split-K / cuBLAS GEMV
            CUDA_CHECK(cudaMemset(dy.p, 0xFF, dy.n * sizeof(float)));
            kernels::matmul(dx.p, dW.p, dy.p, 1, s.K, s.N, impl);
            char name[96];
            std::snprintf(name, sizeof name, "gemv[%s] %dx%d %s", impl == kernels::MatmulImpl::Naive ? "naive"
                          : impl == kernels::MatmulImpl::Cublas ? "cublas" : "splitk", s.K, s.N, s.what);
            check(name, dy.host(), ref, kRdAtol, kRdRtol);
        }
    }
}

// GPU attention (kv_append + scores + causal softmax + P@V) vs cpu::attention.
// The caches start with the same random contents, so cases with pos0 > 0 test attending to EARLIER tokens
// already in the cache (the decode path of Phase 5 and chunked prefill).
void test_attention() {
    struct Case { int T, pos0, H, hd; const char* what; };
    const Case cases[] = {
        {253, 0, 12, 64, "prefill 253 tok (Small heads)"},
        {1, 300, 12, 64, "decode: 1 tok at pos 300"},
        {1, 0, 12, 64, "decode: first token"},
        {17, 40, 16, 64, "chunk: 17 tok at pos 40 (Medium heads)"},
        {64, 0, 25, 64, "prefill 64 tok (XL heads)"},
        {1, 1023, 25, 64, "decode: last position 1023 (XL heads)"},
        {1024, 0, 12, 64, "prefill full context 1024"},
        {33, 991, 12, 64, "chunk: 33 tok ending at 1023"},
        {2, 0, 12, 64, "prefill 2 tok"},
        {1, 63, 12, 64, "decode: exactly 64 keys"},
        {1, 64, 12, 64, "decode: 65 keys"},
    };
    const int n_ctx = 1024;
    for (const auto& c : cases) {
        const int d = c.H * c.hd;
        auto qkv = random_vec(static_cast<size_t>(c.T) * 3 * d, -2, 2);
        auto kc = random_vec(static_cast<size_t>(c.H) * n_ctx * c.hd, -2, 2);
        auto vc = random_vec(kc.size(), -2, 2);
        std::vector<float> ref(static_cast<size_t>(c.T) * d), cpu_scores(static_cast<size_t>(c.T) * c.H * n_ctx);
        std::vector<float> kc_ref = kc, vc_ref = vc;
        cpu::attention(ref.data(), qkv.data(), kc_ref.data(), vc_ref.data(), cpu_scores.data(), c.T, c.pos0, c.H, c.hd,
                       n_ctx);

        for (auto reduce : {kernels::ReduceImpl::Tree, kernels::ReduceImpl::Warp}) {
            DevBuf<float> dqkv(qkv), dkc(kc), dvc(vc), dout(ref.size());
            DevBuf<float> dscores(kernels::attention_scratch_floats(c.H, c.T, c.pos0));
            kernels::attention(dout.p, dqkv.p, dkc.p, dvc.p, dscores.p, c.T, c.pos0, c.H, c.hd, n_ctx, 0, reduce);
            char name[96];
            std::snprintf(name, sizeof name, "attention[%s] %s", reduce == kernels::ReduceImpl::Warp ? "warp" : "tree",
                          c.what);
            check(name, dout.host(), ref, kRdAtol, kRdRtol);
            // the cache update must be an exact copy
            check("  k_cache after append", dkc.host(), kc_ref, 0.0, 0.0);
            check("  v_cache after append", dvc.host(), vc_ref, 0.0, 0.0);
        }
        DevBuf<float> dqkv(qkv), dkc(kc), dvc(vc), dout(ref.size());
        CUDA_CHECK(cudaMemset(dout.p, 0xFF, dout.n * sizeof(float)));  // NaN-fill: catches unwritten outputs
        kernels::attention_fused(dout.p, dqkv.p, dkc.p, dvc.p, c.T, c.pos0, c.H, c.hd, n_ctx);
        check(std::string("attention[FUSED] ") + c.what, dout.host(), ref, kRdAtol, kRdRtol);
        check("  k_cache after append", dkc.host(), kc_ref, 0.0, 0.0);
        check("  v_cache after append", dvc.host(), vc_ref, 0.0, 0.0);
    }
}

// Fused epilogues vs matmul + separate bias/GELU/residual kernels: must be bit-identical (same arithmetic).
void test_linear_fused() {
    using kernels::Epilogue;
    struct Shape { int M, K, N; };
    for (const auto& s : {Shape{253, 768, 3072}, Shape{64, 3072, 768}, Shape{17, 100, 33}, Shape{1, 768, 3072},
                          Shape{1, 3072, 768}, Shape{1, 100, 33}, Shape{1, 7, 4}, Shape{1, 64, 8192}}) {
        auto A = random_vec(static_cast<size_t>(s.M) * s.K), B = random_vec(static_cast<size_t>(s.K) * s.N);
        auto bias = random_vec(s.N), x0 = random_vec(static_cast<size_t>(s.M) * s.N, -50, 50);
        for (auto impl : {kernels::MatmulImpl::TiledReg, kernels::MatmulImpl::TiledRegK})
        for (auto epi : {Epilogue::Bias, Epilogue::BiasGelu, Epilogue::BiasResidual}) {
            const size_t n = static_cast<size_t>(s.M) * s.N;
            DevBuf<float> dA(A), dB(B), db(bias), sep(n), dx(x0), fused(x0);
            kernels::matmul(dA.p, dB.p, sep.p, s.M, s.K, s.N, impl);
            kernels::bias_add(sep.p, db.p, s.M, s.N);
            if (epi == Epilogue::BiasGelu) kernels::gelu(sep.p, n);
            if (epi == Epilogue::BiasResidual) kernels::residual_add(dx.p, sep.p, n);
            kernels::linear_fused(dA.p, dB.p, db.p, fused.p, s.M, s.K, s.N, epi, impl);
            char name[96];
            std::snprintf(name, sizeof name, "linear_fused[%s,%s] %dx%dx%d", kernels::to_string(impl),
                          epi == Epilogue::Bias ? "bias" : epi == Epilogue::BiasGelu ? "bias+gelu" : "bias+resid", s.M,
                          s.K, s.N);
            check(name, fused.host(), epi == Epilogue::BiasResidual ? dx.host() : sep.host(), 0.0, 0.0);
        }
    }
}

// FP16 storage, FP32 arithmetic. The reference gets inputs that were ROUNDED to FP16 first (round trip through the
// conversion kernels), so it checks the kernels themselves at the normal FP32 tolerance, not the rounding.
std::vector<float> round_to_half(const std::vector<float>& v, int rows, int cols) {
    DevBuf<float> f(v), back(v.size());
    DevBuf<kernels::half_bits> h(v.size());
    kernels::float_to_half(f.p, h.p, rows, cols, cols);
    kernels::half_to_float(h.p, back.p, rows, cols, cols);
    return back.host();
}

void test_half() {
    using kernels::Epilogue;
    struct Shape { int M, K, N, ld; const char* what; };
    for (const auto& s : {Shape{1, 768, 3072, 3072, "fc"}, Shape{1, 3072, 768, 768, "fcproj"},
                          Shape{1, 768, 50257, 50264, "LM head (padded)"}, Shape{1, 1600, 4800, 4800, "XL qkv"},
                          Shape{1, 100, 33, 33, "odd (scalar path)"}, Shape{253, 768, 2304, 2304, "qkv"},
                          Shape{64, 3072, 768, 768, "fcproj"}, Shape{8, 768, 50257, 50264, "LM head (padded)"},
                          Shape{17, 100, 33, 40, "odd"}}) {
        auto A = random_vec(static_cast<size_t>(s.M) * s.K);
        auto B = round_to_half(random_vec(static_cast<size_t>(s.K) * s.N), s.K, s.N);
        std::vector<float> ref(static_cast<size_t>(s.M) * s.N);
        cpu::matmul(ref.data(), A.data(), B.data(), nullptr, s.M, s.K, s.N);
        DevBuf<float> dA(A), dB(B), out(ref.size());
        DevBuf<kernels::half_bits> dH(static_cast<size_t>(s.K) * s.ld);
        kernels::float_to_half(dB.p, dH.p, s.K, s.N, s.ld);
        CUDA_CHECK(cudaMemset(out.p, 0xFF, out.n * sizeof(float)));
        kernels::linear_half(dA.p, dH.p, s.ld, nullptr, out.p, s.M, s.K, s.N, Epilogue::None);
        char name[96];
        std::snprintf(name, sizeof name, "linear_half %dx%dx%d %s", s.M, s.K, s.N, s.what);
        check(name, out.host(), ref, kRdAtol, kRdRtol);
        auto bias = random_vec(s.N), x0 = random_vec(ref.size(), -50, 50);
        for (auto epi : {Epilogue::Bias, Epilogue::BiasGelu, Epilogue::BiasResidual}) {
            DevBuf<float> db(bias), sep(out.host()), dx(x0), fused(x0);
            kernels::bias_add(sep.p, db.p, s.M, s.N);
            if (epi == Epilogue::BiasGelu) kernels::gelu(sep.p, ref.size());
            if (epi == Epilogue::BiasResidual) kernels::residual_add(dx.p, sep.p, ref.size());
            kernels::linear_half(dA.p, dH.p, s.ld, db.p, fused.p, s.M, s.K, s.N, epi);
            check("  epilogue bit-identical", fused.host(), epi == Epilogue::BiasResidual ? dx.host() : sep.host(), 0.0, 0.0);
        }
    }
    struct Case { int T, pos0, H; };
    const int hd = 64, n_ctx = 1024;
    for (const auto& c : {Case{253, 0, 12}, Case{1, 300, 12}, Case{1, 0, 12}, Case{17, 40, 16}, Case{1, 1023, 25}, Case{1024, 0, 12}}) {
        const int d = c.H * hd;
        auto qkv = round_to_half(random_vec(static_cast<size_t>(c.T) * 3 * d, -2, 2), c.T, 3 * d);
        auto kc = round_to_half(random_vec(static_cast<size_t>(c.H) * n_ctx * hd, -2, 2), c.H * n_ctx, hd);
        auto vc = round_to_half(random_vec(kc.size(), -2, 2), c.H * n_ctx, hd);
        std::vector<float> ref(static_cast<size_t>(c.T) * d), sc(static_cast<size_t>(c.T) * c.H * n_ctx), kr = kc, vr = vc;
        cpu::attention(ref.data(), qkv.data(), kr.data(), vr.data(), sc.data(), c.T, c.pos0, c.H, hd, n_ctx);
        DevBuf<float> dq(qkv), dk(kc), dv(vc), out(ref.size()), kb(kc.size());
        DevBuf<kernels::half_bits> hk(kc.size()), hv(vc.size());
        kernels::float_to_half(dk.p, hk.p, c.H * n_ctx, hd, hd);
        kernels::float_to_half(dv.p, hv.p, c.H * n_ctx, hd, hd);
        CUDA_CHECK(cudaMemset(out.p, 0xFF, out.n * sizeof(float)));
        kernels::attention_fused(out.p, dq.p, hk.p, hv.p, c.T, c.pos0, c.H, hd, n_ctx);
        char name[96];
        std::snprintf(name, sizeof name, "attention[FUSED,fp16 cache] T=%d pos0=%d H=%d", c.T, c.pos0, c.H);
        check(name, out.host(), ref, kRdAtol, kRdRtol);
        kernels::half_to_float(hk.p, kb.p, c.H * n_ctx, hd, hd);
        check("  k_cache after append", kb.host(), kr, 0.0, 0.0);
    }
}

}  // namespace

int main() {
    std::printf("[F4] embedding / element-wise\n");
    test_embedding();
    test_bias_residual_gelu();
    std::printf("[F4] layernorm\n");
    test_layernorm();
    std::printf("[F3] GEMM: naive / tiled / tiled_reg / cublas\n");
    test_matmul();
    std::printf("[F3] GEMV (decode path, via the M==1 dispatcher): naive / split-K / cublas\n");
    test_gemv();
    std::printf("[F5] attention (unfused: kv_append, scores, causal softmax, P@V)\n");
    test_attention();
    std::printf("[F3/F4] fused linear epilogues (bit-identical to separate kernels)\n");
    test_linear_fused();
    std::printf("[stretch] FP16 weights + KV cache\n");
    test_half();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("%d/%d tests passed -> %s\n", g_tests - g_failures, g_tests, g_failures ? "FAIL" : "PASS");
    return g_failures ? 1 : 0;
}
