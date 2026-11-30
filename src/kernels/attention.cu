// Owner: Saad Hussain (F5)
#include "kernels/attention.h"

#include <algorithm>
#include <cmath>

#include <math_constants.h>

#include "common/cuda_check.h"
#include "kernels/block_reduce.cuh"

namespace gpt2::kernels {

namespace {

// 1) Append the K and V rows of the T new tokens to the cache.  One thread per (token, channel):
//    reads are contiguous in qkv; writes are contiguous within each head's head_dim slice.
__global__ void kv_append_kernel(float* __restrict__ kc, float* __restrict__ vc, const float* __restrict__ qkv,
                                 int T, int pos0, int hd, int n_ctx, int d) {
    const size_t n = static_cast<size_t>(T) * d;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < n;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(idx / d), c = static_cast<int>(idx % d);
        const int h = c / hd, i = c % hd;
        const size_t dst = (static_cast<size_t>(h) * n_ctx + pos0 + t) * hd + i;
        const size_t src = static_cast<size_t>(t) * 3 * d + c;
        kc[dst] = qkv[src + d];
        vc[dst] = qkv[src + 2 * d];
    }
}

// 2) S[h, t, j] = (q[t, h, :] . K[h, j, :]) * scale  for every key j <= pos0 + t (causal).
//    One thread per score; threadIdx.x walks keys j. Masked (future) scores are not computed at all —
//    the softmax kernel only reads the valid prefix of each row and zeroes the rest.
//    Batched per head via blockIdx.z. q is shared by the whole warp (broadcast).
__global__ void attn_scores_kernel(float* __restrict__ S, const float* __restrict__ qkv, const float* __restrict__ kc,
                                   int T, int Lk, int pos0, int hd, int n_ctx, int d, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;  // key position (absolute)
    const int t = blockIdx.y * blockDim.y + threadIdx.y;  // new-token index
    const int h = blockIdx.z;
    if (t >= T || j > pos0 + t) return;  // also covers j >= Lk, since pos0 + t < Lk
    const float* q = qkv + static_cast<size_t>(t) * 3 * d + h * hd;
    const float* k = kc + (static_cast<size_t>(h) * n_ctx + j) * hd;
    float acc = 0.0f;
    for (int i = 0; i < hd; ++i) acc += q[i] * k[i];
    S[(static_cast<size_t>(h) * T + t) * Lk + j] = acc * scale;
}

// 3) Row-wise causal softmax, "softmax using parallel reduction" (proposal F5).
//    One block per row (h, t); the row has pos0 + t + 1 valid entries.
//    max-reduction -> exp(x - max) -> sum-reduction -> normalize; masked tail set to 0.
//    WARP = false: shared-memory tree reductions (Phase 4 baseline); true: warp-shuffle reductions (Phase 6).
constexpr int kSoftmaxBlock = 256;
template <bool WARP>
__global__ void softmax_causal_kernel(float* __restrict__ S, int T, int Lk, int pos0) {
    __shared__ float buf[kSoftmaxBlock];
    const int r = blockIdx.x;  // row index = h * T + t
    const int t = r % T;
    const int valid = pos0 + t + 1;
    float* row = S + static_cast<size_t>(r) * Lk;

    float m = -CUDART_INF_F;  // (MSVC's INFINITY macro is an overflowing constant expression for nvcc)
    for (int j = threadIdx.x; j < valid; j += kSoftmaxBlock) m = fmaxf(m, row[j]);
    m = block_max<kSoftmaxBlock, WARP>(m, buf);

    float s = 0.0f;
    for (int j = threadIdx.x; j < valid; j += kSoftmaxBlock) {
        const float e = expf(row[j] - m);  // subtracting the max keeps exp() in range
        row[j] = e;
        s += e;
    }
    s = block_sum<kSoftmaxBlock, WARP>(s, buf);

    const float inv = 1.0f / s;
    for (int j = threadIdx.x; j < valid; j += kSoftmaxBlock) row[j] *= inv;
    for (int j = valid + threadIdx.x; j < Lk; j += kSoftmaxBlock) row[j] = 0.0f;
}

// 4) out[t, h*hd + i] = sum_{j <= pos0+t} P[h, t, j] * V[h, j, i].
//    threadIdx.x walks the head dimension i, so a warp reads 32 consecutive floats of a V row (coalesced)
//    while P[h, t, j] is a broadcast. Writing to column h*hd + i merges the heads in place.
__global__ void attn_av_kernel(float* __restrict__ out, const float* __restrict__ P, const float* __restrict__ vc,
                               int T, int Lk, int pos0, int hd, int n_ctx, int d) {
    const int t = blockIdx.x * blockDim.y + threadIdx.y;
    const int h = blockIdx.y;
    if (t >= T) return;
    const float* p = P + (static_cast<size_t>(h) * T + t) * Lk;
    const float* v = vc + static_cast<size_t>(h) * n_ctx * hd;
    const int valid = pos0 + t + 1;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < valid; ++j) acc += p[j] * v[static_cast<size_t>(j) * hd + i];
        out[static_cast<size_t>(t) * d + h * hd + i] = acc;
    }
}

}  // namespace

void attention(float* out, const float* qkv, float* k_cache, float* v_cache, float* scores, int T, int pos0,
               int n_head, int head_dim, int n_ctx, cudaStream_t stream, ReduceImpl reduce) {
    const int d = n_head * head_dim;
    const int Lk = pos0 + T;  // keys visible to the last new token
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    {
        const size_t n = static_cast<size_t>(T) * d;
        const int grid = static_cast<int>(std::min<size_t>((n + 255) / 256, 65535));
        kv_append_kernel<<<grid, 256, 0, stream>>>(k_cache, v_cache, qkv, T, pos0, head_dim, n_ctx, d);
        CUDA_CHECK_LAST();
    }
    {
        const dim3 block(32, 8);
        const dim3 grid(ceil_div(Lk, block.x), ceil_div(T, block.y), n_head);
        attn_scores_kernel<<<grid, block, 0, stream>>>(scores, qkv, k_cache, T, Lk, pos0, head_dim, n_ctx, d, scale);
        CUDA_CHECK_LAST();
    }
    if (reduce == ReduceImpl::Warp) softmax_causal_kernel<true><<<n_head * T, kSoftmaxBlock, 0, stream>>>(scores, T, Lk, pos0);
    else softmax_causal_kernel<false><<<n_head * T, kSoftmaxBlock, 0, stream>>>(scores, T, Lk, pos0);
    CUDA_CHECK_LAST();
    {
        const dim3 block(32, 8);  // 32 lanes over head_dim, 8 tokens per block
        const dim3 grid(ceil_div(T, block.y), n_head);
        attn_av_kernel<<<grid, block, 0, stream>>>(out, scores, v_cache, T, Lk, pos0, head_dim, n_ctx, d);
        CUDA_CHECK_LAST();
    }
}

}  // namespace gpt2::kernels
