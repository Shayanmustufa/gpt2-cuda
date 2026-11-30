// Owner: Saad Hussain (F5)
// Causal multi-head self-attention on the GPU (unfused baseline, decision Q17).
#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "kernels/block_reduce.cuh"

namespace gpt2::kernels {

// Scratch floats needed by attention() for the score/probability matrix [n_head, T, pos0 + T].
inline size_t attention_scratch_floats(int n_head, int T, int pos0) {
    return static_cast<size_t>(n_head) * T * (pos0 + T);
}

// T new tokens at absolute positions pos0 .. pos0+T-1 (T > 1: prefill, T == 1: decode step).
//   qkv               [T, 3d]  fused projections (Q | K | V, each split into heads of head_dim)
//   k_cache, v_cache  [n_head, n_ctx, head_dim] for THIS layer (decision D3); the T new K/V rows are appended
//   scores            scratch, >= attention_scratch_floats(n_head, T, pos0)
//   out               [T, d]   merged heads
// Four kernels: kv_append -> scores (QK^T * scale, causal) -> softmax (block reductions) -> P @ V.
// reduce: softmax reductions — Tree (Phase-4 baseline) or Warp shuffles (Phase 6, default).
void attention(float* out, const float* qkv, float* k_cache, float* v_cache, float* scores, int T, int pos0,
               int n_head, int head_dim, int n_ctx, cudaStream_t stream = 0, ReduceImpl reduce = ReduceImpl::Warp);

}  // namespace gpt2::kernels
