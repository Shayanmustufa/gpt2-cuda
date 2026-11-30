// Owner: Saad Hussain (F5)
// Fused causal attention (Phase 7): scores, softmax and P@V in one kernel using the ONLINE softmax, so the
// [n_head, T, T] score matrix is never written to memory.
//
// Online softmax: keep, per (head, query), a running max m, a running sum s and a running output o. For a new score e:
//     m' = max(m, e);  s' = s * exp(m - m') + exp(e - m');  o' = o * exp(m - m') + exp(e - m') * v
// and the result is o / s. Partial states (m, s, o) over disjoint key ranges combine with the same formula, which is
// what lets the decode path split the keys over many blocks.
#include <cmath>
#include <stdexcept>

#include <math_constants.h>

#include "common/cuda_check.h"
#include "kernels/attention.h"
#include "kernels/block_reduce.cuh"
#include "kernels/half_util.cuh"

namespace gpt2::kernels {

namespace {

constexpr int kHd = 64;  // head_dim of every GPT-2 size

// C = cache element type: float, or __half for the FP16 cache (values are converted to FP32 on load).
template <typename C>
__global__ void kv_append_fused_kernel(C* __restrict__ kc, C* __restrict__ vc, const float* __restrict__ qkv,
                                       int T, int pos0, int n_ctx, int d) {
    const size_t n = static_cast<size_t>(T) * d;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < n;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(idx / d), c = static_cast<int>(idx % d);
        const size_t dst = (static_cast<size_t>(c / kHd) * n_ctx + pos0 + t) * kHd + c % kHd;
        const size_t src = static_cast<size_t>(t) * 3 * d + c;
        put(kc[dst], qkv[src + d]);
        put(vc[dst], qkv[src + 2 * d]);
    }
}

// ---------------------------------------------------------------------------------------------- prefill (T > 1)
// One 32x32 block per (head, 32 queries). Warp = query, lane = key inside the current 32-key tile. For every key tile
// the block loads K and V into shared memory (each element once per block), each warp computes 32 scores, updates its
// online-softmax state with warp shuffles, and accumulates P@V (a lane owns 2 of the 64 output channels).
// K is stored transposed and padded (stride 33) so both the tile load and the dot products are bank-conflict free.
template <typename C>
__global__ void attn_prefill_fused_kernel(float* __restrict__ out, const float* __restrict__ qkv,
                                          const C* __restrict__ kc, const C* __restrict__ vc, int T, int pos0,
                                          int n_ctx, int d, float scale) {
    __shared__ float Q[32][kHd], Kt[kHd][33], V[32][kHd], P[32][32];
    const int tx = threadIdx.x, ty = threadIdx.y, h = blockIdx.y;
    const int t = blockIdx.x * 32 + ty;
    const bool live = t < T;
    const C* kh = kc + static_cast<size_t>(h) * n_ctx * kHd;
    const C* vh = vc + static_cast<size_t>(h) * n_ctx * kHd;
    if (live) {
        const float* q = qkv + static_cast<size_t>(t) * 3 * d + h * kHd;
        Q[ty][tx] = q[tx];
        Q[ty][tx + 32] = q[tx + 32];
    }
    float m = -CUDART_INF_F, s = 0.0f, o0 = 0.0f, o1 = 0.0f;
    const int j_end = pos0 + min(T, static_cast<int>(blockIdx.x) * 32 + 32);  // keys visible to this query tile
    for (int j0 = 0; j0 < j_end; j0 += 32) {
        const int jk = j0 + ty;
        if (jk < j_end) {
            const C* k = kh + static_cast<size_t>(jk) * kHd;
            const C* v = vh + static_cast<size_t>(jk) * kHd;
            Kt[tx][ty] = to_f(k[tx]);
            Kt[tx + 32][ty] = to_f(k[tx + 32]);
            V[ty][tx] = to_f(v[tx]);
            V[ty][tx + 32] = to_f(v[tx + 32]);
        }
        __syncthreads();
        const int j = j0 + tx;
        const bool valid = live && j <= pos0 + t;  // causal mask (pos0 + t < j_end for live rows)
        float e = -CUDART_INF_F;
        if (valid) {
            float acc = 0.0f;
#pragma unroll 8
            for (int c = 0; c < kHd; ++c) acc += Q[ty][c] * Kt[c][tx];
            e = acc * scale;
        }
        const float m_new = fmaxf(m, warp_max(e));
        const float r = expf(m - m_new);
        const float p = valid ? expf(e - m_new) : 0.0f;
        s = s * r + warp_sum(p);
        m = m_new;
        P[ty][tx] = p;
        __syncthreads();
        o0 *= r;
        o1 *= r;
        const int nk = min(32, j_end - j0);
        for (int k = 0; k < nk; ++k) {
            const float pk = P[ty][k];
            o0 += pk * V[k][tx];
            o1 += pk * V[k][tx + 32];
        }
        __syncthreads();
    }
    if (live) {
        float* o = out + static_cast<size_t>(t) * d + h * kHd;
        o[tx] = o0 / s;
        o[tx + 32] = o1 / s;
    }
}

// ---------------------------------------------------------------------------------------------- decode (T == 1)
// Grid = (key chunks) x (heads). Each warp owns one key at a time (every 8th key of the chunk): its 32 lanes read that
// key's 64 K floats and 64 V floats (coalesced 256-byte rows), get the score with a warp sum, and update the warp's
// online-softmax state in registers. The 8 warp states are combined in shared memory, and the chunk states by
// attn_decode_combine_kernel. The unfused P@V kernel it replaces ran only n_head * 32 useful threads for one token.
constexpr int kChunk = 64;
template <typename C>
__global__ void attn_decode_partial_kernel(float* __restrict__ pm, float* __restrict__ ps, float* __restrict__ po,
                                           const float* __restrict__ qkv, const C* __restrict__ kc,
                                           const C* __restrict__ vc, int Lk, int n_chunks, int n_ctx, float scale) {
    __shared__ float sm[8], ss[8], so[8][kHd];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, h = blockIdx.y;
    const float* q = qkv + h * kHd;
    const float q0 = q[lane], q1 = q[lane + 32];
    const C* kh = kc + static_cast<size_t>(h) * n_ctx * kHd;
    const C* vh = vc + static_cast<size_t>(h) * n_ctx * kHd;
    float m = -CUDART_INF_F, s = 0.0f, o0 = 0.0f, o1 = 0.0f;
    const int j0 = blockIdx.x * kChunk, j1 = min(Lk, j0 + kChunk);
    for (int j = j0 + warp; j < j1; j += 8) {
        const C* k = kh + static_cast<size_t>(j) * kHd;
        const C* v = vh + static_cast<size_t>(j) * kHd;
        const float e = warp_sum(q0 * to_f(k[lane]) + q1 * to_f(k[lane + 32])) * scale;  // identical in all lanes
        const float m_new = fmaxf(m, e);
        const float r = expf(m - m_new), p = expf(e - m_new);
        s = s * r + p;
        o0 = o0 * r + p * to_f(v[lane]);
        o1 = o1 * r + p * to_f(v[lane + 32]);
        m = m_new;
    }
    if (lane == 0) {
        sm[warp] = m;
        ss[warp] = s;
    }
    so[warp][lane] = o0;
    so[warp][lane + 32] = o1;
    __syncthreads();
    if (threadIdx.x < kHd) {
        float M = -CUDART_INF_F, S = 0.0f, O = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) M = fmaxf(M, sm[w]);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float f = expf(sm[w] - M);  // 0 for warps that had no key (m = -inf)
            S += ss[w] * f;
            O += so[w][threadIdx.x] * f;
        }
        const int c = h * n_chunks + blockIdx.x;
        po[static_cast<size_t>(c) * kHd + threadIdx.x] = O;
        if (threadIdx.x == 0) {
            pm[c] = M;
            ps[c] = S;
        }
    }
}

__global__ void attn_decode_combine_kernel(float* __restrict__ out, const float* __restrict__ pm,
                                           const float* __restrict__ ps, const float* __restrict__ po, int n_chunks) {
    const int h = blockIdx.x, c0 = h * n_chunks;
    float M = -CUDART_INF_F, S = 0.0f, O = 0.0f;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, pm[c0 + c]);
    for (int c = 0; c < n_chunks; ++c) {
        const float f = expf(pm[c0 + c] - M);
        S += ps[c0 + c] * f;
        O += po[static_cast<size_t>(c0 + c) * kHd + threadIdx.x] * f;
    }
    out[h * kHd + threadIdx.x] = O / S;
}

float* decode_workspace(size_t floats) {
    static float* buf = nullptr;
    static size_t cap = 0;
    if (floats > cap) {
        if (buf) CUDA_CHECK(cudaFree(buf));
        CUDA_CHECK(cudaMalloc(&buf, floats * sizeof(float)));
        cap = floats;
    }
    return buf;
}

}  // namespace

template <typename C>
static void attention_fused_impl(float* out, const float* qkv, C* k_cache, C* v_cache, int T, int pos0, int n_head,
                                 int head_dim, int n_ctx, cudaStream_t stream) {
    if (head_dim != kHd) throw std::invalid_argument("fused attention needs head_dim == 64 (all GPT-2 sizes)");
    const int d = n_head * head_dim, Lk = pos0 + T;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    kv_append_fused_kernel<C><<<ceil_div(T * d, 256), 256, 0, stream>>>(k_cache, v_cache, qkv, T, pos0, n_ctx, d);
    CUDA_CHECK_LAST();
    if (T > 1) {
        attn_prefill_fused_kernel<C><<<dim3(ceil_div(T, 32), n_head), dim3(32, 32), 0, stream>>>(
            out, qkv, k_cache, v_cache, T, pos0, n_ctx, d, scale);
        CUDA_CHECK_LAST();
        return;
    }
    const int n_chunks = ceil_div(Lk, kChunk);
    const size_t states = static_cast<size_t>(n_head) * ceil_div(n_ctx, kChunk);
    float* pm = decode_workspace(states * (2 + kHd));
    float *ps = pm + states, *po = ps + states;
    attn_decode_partial_kernel<C><<<dim3(n_chunks, n_head), 256, 0, stream>>>(pm, ps, po, qkv, k_cache, v_cache, Lk,
                                                                          n_chunks, n_ctx, scale);
    CUDA_CHECK_LAST();
    attn_decode_combine_kernel<<<n_head, kHd, 0, stream>>>(out, pm, ps, po, n_chunks);
    CUDA_CHECK_LAST();
}

void attention_fused(float* out, const float* qkv, float* k_cache, float* v_cache, int T, int pos0, int n_head,
                     int head_dim, int n_ctx, cudaStream_t stream) {
    attention_fused_impl(out, qkv, k_cache, v_cache, T, pos0, n_head, head_dim, n_ctx, stream);
}

void attention_fused(float* out, const float* qkv, half_bits* k_cache, half_bits* v_cache, int T, int pos0, int n_head,
                     int head_dim, int n_ctx, cudaStream_t stream) {
    attention_fused_impl(out, qkv, reinterpret_cast<__half*>(k_cache), reinterpret_cast<__half*>(v_cache), T, pos0,
                         n_head, head_dim, n_ctx, stream);
}

}  // namespace gpt2::kernels
