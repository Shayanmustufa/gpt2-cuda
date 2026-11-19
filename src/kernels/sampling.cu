// Owner: Shayan Mustafa (F7)
// One thread block of 1024 threads handles the whole vocabulary (V = 50,257 -> ~50 logits per thread).
// The work per token is tiny (one pass over 200 KB), so a single block avoids any inter-block coordination.
//
// Ranking key: a 64-bit integer that orders tokens by (logit desc, token id asc), so "the k largest keys" is
// EXACTLY the CPU's top-k set, ties included:
//     key = (monotonic_uint(logit) << 32) | (0xFFFFFFFF - id)
// monotonic_uint maps float bits to an unsigned int with the same ordering (flip all bits of negatives,
// flip only the sign bit of positives). Keys are unique because ids are unique.
#include "kernels/sampling.h"

#include <climits>

#include <math_constants.h>

#include "common/cuda_check.h"

namespace gpt2::kernels {

namespace {

constexpr int kBlock = 1024;

__device__ __forceinline__ unsigned long long rank_key(float v, int id) {
    unsigned int b = __float_as_uint(v);
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<unsigned long long>(b) << 32) | (0xFFFFFFFFu - static_cast<unsigned int>(id));
}

__device__ __forceinline__ int key_to_id(unsigned long long key) {
    return static_cast<int>(0xFFFFFFFFu - static_cast<unsigned int>(key & 0xFFFFFFFFull));
}

// Greedy: block-wide max of rank keys (max logit, lowest id on ties) via a shared-memory tree.
__global__ void argmax_kernel(const float* __restrict__ logits, int V, int* __restrict__ out) {
    __shared__ unsigned long long buf[kBlock];
    unsigned long long best = 0;
    for (int i = threadIdx.x; i < V; i += kBlock) {
        const unsigned long long k = rank_key(logits[i], i);
        best = k > best ? k : best;
    }
    buf[threadIdx.x] = best;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && buf[threadIdx.x + s] > buf[threadIdx.x]) buf[threadIdx.x] = buf[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = key_to_id(buf[0]);
}

__global__ void sample_kernel(const float* __restrict__ logits, int V, int k, float inv_t, float u,
                              int* __restrict__ out) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned long long s_prefix;
    __shared__ int s_remaining;
    __shared__ float fbuf[kBlock];
    __shared__ double dbuf[kBlock];
    __shared__ int s_choice, s_last_kept;
    const int tid = threadIdx.x;

    // ---- 1) top-k threshold by radix select: 8 passes, 8 bits each, from the most significant byte.
    // Each pass histograms the next byte of the keys that still match the selected prefix, then picks the
    // bucket containing the k-th largest key. After 8 passes the prefix IS the k-th largest key.
    unsigned long long thresh = 0;  // keep keys >= thresh; 0 keeps everything
    if (k > 0 && k < V) {
        unsigned long long prefix = 0, mask = 0;
        int remaining = k;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < V; i += kBlock) {
                const unsigned long long key = rank_key(logits[i], i);
                if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFF], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0, b = 255;
                for (; b > 0; --b) {
                    if (cum + static_cast<int>(hist[b]) >= remaining) break;
                    cum += hist[b];
                }
                s_remaining = remaining - cum;
                s_prefix = prefix | (static_cast<unsigned long long>(b) << shift);
            }
            __syncthreads();
            remaining = s_remaining;
            prefix = s_prefix;
            mask |= 0xFFull << shift;
            __syncthreads();
        }
        thresh = prefix;
    }

    // ---- 2) max logit (always kept) for a numerically safe softmax
    float m = -CUDART_INF_F;
    for (int i = tid; i < V; i += kBlock) m = fmaxf(m, logits[i]);
    fbuf[tid] = m;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) fbuf[tid] = fmaxf(fbuf[tid], fbuf[tid + s]);
        __syncthreads();
    }
    const float mx = fbuf[0];

    // ---- 3) each thread owns a CONTIGUOUS chunk of ids so the CDF is walked in ascending id order.
    const int chunk = (V + kBlock - 1) / kBlock;
    const int begin = min(V, tid * chunk), end = min(V, begin + chunk);
    double local = 0.0;
    int last_kept = -1;
    for (int i = begin; i < end; ++i) {
        if (rank_key(logits[i], i) >= thresh) {
            local += static_cast<double>(expf((logits[i] - mx) * inv_t));
            last_kept = i;
        }
    }

    // ---- 4) inclusive prefix sum of the per-thread masses (Hillis-Steele scan, log2(1024) = 10 steps)
    if (tid == 0) { s_choice = INT_MAX; s_last_kept = -1; }
    dbuf[tid] = local;
    __syncthreads();
    for (int off = 1; off < kBlock; off <<= 1) {
        const double add = tid >= off ? dbuf[tid - off] : 0.0;
        __syncthreads();
        dbuf[tid] += add;
        __syncthreads();
    }
    const double inclusive = dbuf[tid], exclusive = inclusive - local, total = dbuf[kBlock - 1];
    atomicMax(&s_last_kept, last_kept);

    // ---- 5) the thread whose mass interval contains u * total walks its chunk to find the token
    const double target = static_cast<double>(u) * total;
    if (local > 0.0 && exclusive <= target && target < inclusive) {
        double cum = exclusive;
        int pick = last_kept;  // rounding fallback inside the chunk
        for (int i = begin; i < end; ++i) {
            if (rank_key(logits[i], i) >= thresh) {
                cum += static_cast<double>(expf((logits[i] - mx) * inv_t));
                if (cum > target) { pick = i; break; }
            }
        }
        atomicMin(&s_choice, pick);
    }
    __syncthreads();
    if (tid == 0) *out = s_choice != INT_MAX ? s_choice : s_last_kept;  // CPU also falls back to the last kept
}

}  // namespace

void sample(const float* d_logits, int V, const SamplingParams& p, float u, int* d_out, cudaStream_t stream) {
    if (p.greedy || p.temperature <= 0.0f) {
        argmax_kernel<<<1, kBlock, 0, stream>>>(d_logits, V, d_out);
    } else {
        sample_kernel<<<1, kBlock, 0, stream>>>(d_logits, V, p.top_k, 1.0f / p.temperature, u, d_out);
    }
    CUDA_CHECK_LAST();
}

}  // namespace gpt2::kernels
