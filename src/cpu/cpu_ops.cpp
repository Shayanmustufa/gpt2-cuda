// Owner: Shayan Mustafa (F8)
// One source for both CPU baselines: built without /openmp the pragmas are ignored (serial baseline);
// built with /openmp:llvm they parallelize the outer loops (OpenMP baseline). No hand-written SIMD
// intrinsics (decision Q24) — inner loops are written so the compiler can auto-vectorize them (AVX2).
#include "cpu/cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace gpt2::cpu {

namespace {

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

}  // namespace

void embedding(float* out, const int* ids, int T, int pos0, const float* wte, const float* wpe, int d) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float* te = wte + static_cast<size_t>(ids[t]) * d;
        const float* pe = wpe + static_cast<size_t>(pos0 + t) * d;
        float* o = out + static_cast<size_t>(t) * d;
        for (int i = 0; i < d; ++i) o[i] = te[i] + pe[i];
    }
}

void layernorm(float* out, const float* in, const float* w, const float* b, int T, int d, float eps) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float* x = in + static_cast<size_t>(t) * d;
        float* o = out + static_cast<size_t>(t) * d;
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
}

void matmul(float* out, const float* in, const float* W, const float* bias, int M, int K, int N) {
    // Cache blocking: each task owns an MB x NB tile of `out` (8 rows x 256 cols = 8 KB, stays in L1).
    // For every k, one 1 KB row-slice of W is loaded once and reused for MB rows; the innermost loop runs
    // over contiguous columns so it vectorizes. Tiles are independent => parallel over (row tile, col tile),
    // which also gives parallelism for decode where M == 1.
    constexpr int MB = 8, NB = 256;
    const int mt = (M + MB - 1) / MB, nt = (N + NB - 1) / NB;
#pragma omp parallel for collapse(2) schedule(static)
    for (int ib = 0; ib < mt; ++ib) {
        for (int jb = 0; jb < nt; ++jb) {
            const int i0 = ib * MB, i1 = std::min(M, i0 + MB);
            const int j0 = jb * NB, nj = std::min(N, j0 + NB) - j0;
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
    }
}

void gelu(float* x, size_t n) {
    const float c = 0.7978845608028654f;  // sqrt(2 / pi)
    const long long nn = static_cast<long long>(n);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < nn; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
    }
}

void add_inplace(float* x, const float* y, size_t n) {
    const long long nn = static_cast<long long>(n);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < nn; ++i) x[i] += y[i];
}

void attention(float* out, const float* qkv, float* k_cache, float* v_cache, float* scores, int T, int pos0,
               int n_head, int head_dim, int n_ctx) {
    const int d = n_head * head_dim;
    const size_t row = 3 * static_cast<size_t>(d);

    // 1) Append the K and V rows of the T new tokens to this layer's cache.
#pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_head; ++h) {
            const float* k = qkv + t * row + d + h * head_dim;
            const float* v = qkv + t * row + 2 * d + h * head_dim;
            const size_t dst = (static_cast<size_t>(h) * n_ctx + pos0 + t) * head_dim;
            std::memcpy(k_cache + dst, k, head_dim * sizeof(float));
            std::memcpy(v_cache + dst, v, head_dim * sizeof(float));
        }
    }

    // 2) For every (token, head): scores over cached positions 0..p (causal), softmax, weighted sum of V.
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_head; ++h) {
            const int p = pos0 + t;  // absolute position: attends to 0..p inclusive
            const float* q = qkv + t * row + h * head_dim;
            const float* kh = k_cache + static_cast<size_t>(h) * n_ctx * head_dim;
            const float* vh = v_cache + static_cast<size_t>(h) * n_ctx * head_dim;
            float* s = scores + (static_cast<size_t>(t) * n_head + h) * n_ctx;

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

            float* o = out + static_cast<size_t>(t) * d + h * head_dim;
            std::memset(o, 0, head_dim * sizeof(float));
            for (int j = 0; j <= p; ++j) {
                const float wgt = s[j] * inv;
                const float* v = vh + static_cast<size_t>(j) * head_dim;
                for (int i = 0; i < head_dim; ++i) o[i] += wgt * v[i];
            }
        }
    }
}

void lm_head(float* logits, const float* x, const float* wte, int M, int d, int V) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int m = 0; m < M; ++m) {
        for (int v = 0; v < V; ++v) {
            logits[static_cast<size_t>(m) * V + v] = dot(x + static_cast<size_t>(m) * d, wte + static_cast<size_t>(v) * d, d);
        }
    }
}

}  // namespace gpt2::cpu
