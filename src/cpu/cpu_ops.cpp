// Owner: Shayan Mustafa (F8)
// One source for both CPU baselines: built without /openmp the pragmas are ignored (serial baseline);
// built with /openmp:llvm they parallelize the outer loops (OpenMP baseline). No hand-written SIMD
// intrinsics (decision Q24) — inner loops are written so the compiler can auto-vectorize them (AVX2).
//
// Structure: every parallel loop only DISTRIBUTES tasks; the work of one task lives in a separate
// non-inlined helper (`*_task`). Reason (measured, Phase 6): MSVC outlines an OpenMP region into a function
// that reads the shared variables through a context pointer, and its auto-vectorizer then rejects the inner
// loops (C5002 reason 501: "induction variable/bound not local"). Inside a helper, all values are plain
// parameters, so the inner loops vectorize identically in the serial and the OpenMP build.
#include "cpu/cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _MSC_VER
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE __attribute__((noinline))
#endif

namespace gpt2::cpu {

namespace {

int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Dot product with 8 independent partial sums: lets the compiler use 8-wide SIMD without needing to
// reorder a single sequential sum (which /fp:precise forbids). The summation order is fixed => deterministic.
inline float dot(const float* a, const float* b, int n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int k = 0;
    for (; k + 8 <= n; k += 8)
        for (int l = 0; l < 8; ++l) acc[l] += a[k + l] * b[k + l];
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; k < n; ++k) s += a[k] * b[k];
    return s;
}

NOINLINE void embedding_task(float* o, const float* te, const float* pe, int d) {
    for (int i = 0; i < d; ++i) o[i] = te[i] + pe[i];
}

NOINLINE void layernorm_task(float* o, const float* x, const float* w, const float* b, int d, float eps) {
    // Two-pass mean / variance in double: this is the accuracy reference for the GPU reductions.
    double sum = 0.0;
    for (int i = 0; i < d; ++i) sum += x[i];
    const double mean = sum / d;
    double var = 0.0;
    for (int i = 0; i < d; ++i) {
        const double c = x[i] - mean;
        var += c * c;
    }
    var /= d;
    const float rstd = static_cast<float>(1.0 / std::sqrt(var + eps));
    const float m = static_cast<float>(mean);
    for (int i = 0; i < d; ++i) o[i] = (x[i] - m) * rstd * w[i] + b[i];
}

// out[i0..i1, j0..j0+nj) = in[i0..i1, :] @ W[:, j0..j0+nj) (+ bias)
NOINLINE void matmul_task(float* out, const float* in, const float* W, const float* bias, int i0, int i1, int j0,
                          int nj, int K, int N) {
    for (int i = i0; i < i1; ++i) {
        float* o = out + static_cast<size_t>(i) * N + j0;
        if (bias) std::memcpy(o, bias + j0, nj * sizeof(float));
        else std::memset(o, 0, nj * sizeof(float));
    }
    for (int k = 0; k < K; ++k) {
        const float* w = W + static_cast<size_t>(k) * N + j0;
        for (int i = i0; i < i1; ++i) {
            const float a = in[static_cast<size_t>(i) * K + k];
            float* o = out + static_cast<size_t>(i) * N + j0;
            for (int j = 0; j < nj; ++j) o[j] += a * w[j];
        }
    }
}

NOINLINE void gelu_task(float* x, size_t n) {
    const float c = 0.7978845608028654f;  // sqrt(2 / pi)
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
    }
}

NOINLINE void add_task(float* x, const float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] += y[i];
}

// One (token, head) of causal attention: scores over cached positions 0..p, softmax, weighted sum of V.
NOINLINE void attention_task(float* o, const float* q, const float* kh, const float* vh, float* s, int p,
                             int head_dim, float scale) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int j = 0; j <= p; ++j) {
        s[j] = dot(q, kh + static_cast<size_t>(j) * head_dim, head_dim) * scale;
        mx = std::max(mx, s[j]);
    }
    double sum = 0.0;
    for (int j = 0; j <= p; ++j) {
        s[j] = std::exp(s[j] - mx);  // subtract the max for numerical stability
        sum += s[j];
    }
    const float inv = static_cast<float>(1.0 / sum);
    std::memset(o, 0, head_dim * sizeof(float));
    for (int j = 0; j <= p; ++j) {
        const float wgt = s[j] * inv;
        const float* v = vh + static_cast<size_t>(j) * head_dim;
        for (int i = 0; i < head_dim; ++i) o[i] += wgt * v[i];
    }
}

NOINLINE void lm_head_task(float* logits, const float* x, const float* wte, int v0, int v1, int d) {
    for (int v = v0; v < v1; ++v) logits[v] = dot(x, wte + static_cast<size_t>(v) * d, d);
}

constexpr long long kChunk = 16384;  // element-wise ops: one task per 64 KB chunk

}  // namespace

void embedding(float* out, const int* ids, int T, int pos0, const float* wte, const float* wpe, int d) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t)
        embedding_task(out + static_cast<size_t>(t) * d, wte + static_cast<size_t>(ids[t]) * d,
                       wpe + static_cast<size_t>(pos0 + t) * d, d);
}

void layernorm(float* out, const float* in, const float* w, const float* b, int T, int d, float eps) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t)
        layernorm_task(out + static_cast<size_t>(t) * d, in + static_cast<size_t>(t) * d, w, b, d, eps);
}

void matmul(float* out, const float* in, const float* W, const float* bias, int M, int K, int N) {
    // Cache blocking: each task owns an MB x NB tile of `out` (8 rows x 256 cols = 8 KB, stays in L1).
    // For every k, one 1 KB row-slice of W is loaded once and reused for MB rows; the innermost loop runs
    // over contiguous columns so it vectorizes. Tiles are independent => parallel over (row tile, col tile).
    // Decode (M == 1) has a single row tile, so with many threads the column tiles are narrowed to give every
    // thread work (~2 tasks per thread, >= 64 columns so each W row read stays >= 256 contiguous bytes for the
    // hardware prefetcher). The serial build keeps 256-wide tiles.
    constexpr int MB = 8;
    int NB = 256;
    if (M < MB) {
        const int tasks = 2 * max_threads();
        NB = std::clamp(((N + tasks - 1) / tasks + 63) / 64 * 64, 64, 256);
    }
    const int mt = (M + MB - 1) / MB, nt = (N + NB - 1) / NB;
    // dynamic: the i7-14700 mixes fast P-cores and slower E-cores; equal static shares would make every matmul
    // wait for the slowest core. Tiles are coarse (>= 8x64 outputs x K), so the scheduling overhead is negligible.
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (int ib = 0; ib < mt; ++ib) {
        for (int jb = 0; jb < nt; ++jb) {
            const int i0 = ib * MB, j0 = jb * NB;
            matmul_task(out, in, W, bias, i0, std::min(M, i0 + MB), j0, std::min(N, j0 + NB) - j0, K, N);
        }
    }
}

void gelu(float* x, size_t n) {
    const long long chunks = (static_cast<long long>(n) + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(static)
    for (long long c = 0; c < chunks; ++c)
        gelu_task(x + c * kChunk, static_cast<size_t>(std::min<long long>(kChunk, static_cast<long long>(n) - c * kChunk)));
}

void add_inplace(float* x, const float* y, size_t n) {
    const long long chunks = (static_cast<long long>(n) + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(static)
    for (long long c = 0; c < chunks; ++c)
        add_task(x + c * kChunk, y + c * kChunk,
                 static_cast<size_t>(std::min<long long>(kChunk, static_cast<long long>(n) - c * kChunk)));
}

void attention(float* out, const float* qkv, float* k_cache, float* v_cache, float* scores, int T, int pos0,
               int n_head, int head_dim, int n_ctx) {
    const int d = n_head * head_dim;
    const size_t row = 3 * static_cast<size_t>(d);

    // 1) Append the K and V rows of the T new tokens to this layer's cache (cheap copies, serial).
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_head; ++h) {
            const size_t dst = (static_cast<size_t>(h) * n_ctx + pos0 + t) * head_dim;
            std::memcpy(k_cache + dst, qkv + t * row + d + h * head_dim, head_dim * sizeof(float));
            std::memcpy(v_cache + dst, qkv + t * row + 2 * d + h * head_dim, head_dim * sizeof(float));
        }
    }

    // 2) One task per (token, head). Later tokens attend to more positions => dynamic schedule.
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_head; ++h) {
            attention_task(out + static_cast<size_t>(t) * d + h * head_dim, qkv + t * row + h * head_dim,
                           k_cache + static_cast<size_t>(h) * n_ctx * head_dim,
                           v_cache + static_cast<size_t>(h) * n_ctx * head_dim,
                           scores + (static_cast<size_t>(t) * n_head + h) * n_ctx, pos0 + t, head_dim, scale);
        }
    }
}

void lm_head(float* logits, const float* x, const float* wte, int M, int d, int V) {
    constexpr int kVB = 512;  // vocabulary rows per task
    const int vt = (V + kVB - 1) / kVB;
#pragma omp parallel for collapse(2) schedule(static)
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < vt; ++b) {
            lm_head_task(logits + static_cast<size_t>(m) * V, x + static_cast<size_t>(m) * d, wte, b * kVB,
                         std::min(V, (b + 1) * kVB), d);
        }
    }
}

}  // namespace gpt2::cpu
