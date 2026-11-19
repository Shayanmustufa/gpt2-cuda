// Owner: shared — Shayan Mustafa (F4, LayerNorm) and Saad Hussain (F5, softmax)
// Block-wide reductions with a shared-memory tree (PMPP ch. 10). Baseline version: Phase 6 replaces the tree
// with warp-shuffle (__shfl_xor_sync) reductions and measures the difference.
//
// Every thread of the block must call these (they contain __syncthreads). The result is returned to ALL
// threads. `buf` must point to BLOCK floats of shared memory; it can be reused by consecutive calls.
#pragma once

#include <cuda_runtime.h>

namespace gpt2::kernels {

template <int BLOCK>
__device__ __forceinline__ float block_sum(float v, float* buf) {
    static_assert((BLOCK & (BLOCK - 1)) == 0, "BLOCK must be a power of two");
    const int tid = threadIdx.x;
    buf[tid] = v;
    __syncthreads();
    // Each step halves the active threads; active threads stay contiguous (tid < stride) so whole warps retire.
    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) buf[tid] += buf[tid + stride];
        __syncthreads();
    }
    const float total = buf[0];
    __syncthreads();  // make buf safe to reuse
    return total;
}

template <int BLOCK>
__device__ __forceinline__ float block_max(float v, float* buf) {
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

}  // namespace gpt2::kernels
