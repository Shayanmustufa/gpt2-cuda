// Owner: Shayan Mustafa (F8)
// CPU implementations of every GPT-2 operator. They serve two purposes:
//   1. the CPU baselines (serial build: pragmas ignored; OpenMP build: /openmp:llvm) — decision Q24
//   2. the REFERENCE that each GPU kernel is unit-tested against (Phase 3+)
// All tensors are row-major FP32. Weights use HF's [in, out] layout (decision D1).
#pragma once

#include <cstddef>

namespace gpt2::cpu {

// out[t, :] = wte[ids[t], :] + wpe[pos0 + t, :]
void embedding(float* out, const int* ids, int T, int pos0, const float* wte, const float* wpe, int d);

// out[t, :] = (in[t, :] - mean) / sqrt(var + eps) * w + b      (biased variance, like torch.nn.LayerNorm)
void layernorm(float* out, const float* in, const float* w, const float* b, int T, int d, float eps);

// out[M, N] = in[M, K] @ W[K, N] (+ bias[N] if not null)
void matmul(float* out, const float* in, const float* W, const float* bias, int M, int K, int N);

// In-place GELU, tanh approximation (HF "gelu_new"): 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
void gelu(float* x, size_t n);

// x += y
void add_inplace(float* x, const float* y, size_t n);

// Causal multi-head self-attention for T new tokens at absolute positions pos0 .. pos0+T-1.
//   qkv     [T, 3d]  fused projections, laid out Q | K | V, each split into heads of head_dim
//   k_cache, v_cache [n_head, n_ctx, head_dim] for THIS layer (decision D3); the T new K/V rows are appended
//   scores  scratch, >= T * n_head * n_ctx floats
//   out     [T, d]   heads merged back (head h occupies columns h*head_dim .. (h+1)*head_dim-1)
void attention(float* out, const float* qkv, float* k_cache, float* v_cache, float* scores, int T, int pos0,
               int n_head, int head_dim, int n_ctx);

// Tied LM head: logits[m, v] = dot(x[m, :], wte[v, :])   for m < M, v < V
void lm_head(float* logits, const float* x, const float* wte, int M, int d, int V);

}  // namespace gpt2::cpu
