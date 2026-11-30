// Owner: shared — Shayan Mustafa (F4, LayerNorm) and Saad Hussain (F5, softmax)
// Block-wide reductions. Every thread of the block must call these (they contain __syncthreads); the result is
// returned to ALL threads.
//
//   *_tree : shared-memory tree (PMPP ch. 10) — Phase 3/4 baseline. log2(BLOCK) steps, each with a
//            __syncthreads and a shared-memory round trip. `buf` = BLOCK floats of shared memory.
//   *_warp : warp-shuffle (Phase 6). Each warp reduces its 32 values in registers with __shfl_xor_sync
//            (5 steps, no shared memory, no barriers), one shared write per warp, then warp 0 reduces the
//            BLOCK/32 warp results. Only 2 __syncthreads. `buf` = 32 floats of shared memory.
#pragma once

#include <cuda_runtime.h>

namespace gpt2::kernels {

// ---------------------------------------------------------------- tree (baseline)
template <int BLOCK>
__device__ __forceinline__ float block_sum_tree(float v, float* buf) {
    static_assert((BLOCK & (BLOCK - 1)) == 0, "BLOCK must be a power of two");
    const int tid = threadIdx.x;
    buf[tid] = v;
    __syncthreads();
    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) buf[tid] += buf[tid + stride];
        __syncthreads();
    }
    const float total = buf[0];
    __syncthreads();  // make buf safe to reuse
    return total;
}

template <int BLOCK>
__device__ __forceinline__ float block_max_tree(float v, float* buf) {
    static_assert((BLOCK & (BLOCK - 1)) == 0, "BLOCK must be a power of two");
    const int tid = threadIdx.x;
    buf[tid] = v;
    __syncthreads();
    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) buf[tid] = fmaxf(buf[tid], buf[tid + stride]);
        __syncthreads();
    }
    const float m = buf[0];
    __syncthreads();
    return m;
}

// ---------------------------------------------------------------- warp shuffle (optimized)
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <int BLOCK>
__device__ __forceinline__ float block_sum_warp(float v, float* buf) {
    static_assert(BLOCK % 32 == 0 && BLOCK <= 1024, "BLOCK must be a multiple of 32");
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) buf[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? buf[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) buf[0] = v;
    __syncthreads();
    const float total = buf[0];
    __syncthreads();
    return total;
}

template <int BLOCK>
__device__ __forceinline__ float block_max_warp(float v, float* buf) {
    static_assert(BLOCK % 32 == 0 && BLOCK <= 1024, "BLOCK must be a multiple of 32");
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_max(v);
    if (lane == 0) buf[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? buf[threadIdx.x] : -3.402823466e38f;
    if (warp == 0) v = warp_max(v);
    if (threadIdx.x == 0) buf[0] = v;
    __syncthreads();
    const float m = buf[0];
    __syncthreads();
    return m;
}

// Compile-time selection used by the kernels: Warp = true -> shuffle version.
template <int BLOCK, bool Warp>
__device__ __forceinline__ float block_sum(float v, float* buf) {
    if constexpr (Warp) return block_sum_warp<BLOCK>(v, buf);
    else return block_sum_tree<BLOCK>(v, buf);
}

template <int BLOCK, bool Warp>
__device__ __forceinline__ float block_max(float v, float* buf) {
    if constexpr (Warp) return block_max_warp<BLOCK>(v, buf);
    else return block_max_tree<BLOCK>(v, buf);
}

enum class ReduceImpl { Tree, Warp };

}  // namespace gpt2::kernels
