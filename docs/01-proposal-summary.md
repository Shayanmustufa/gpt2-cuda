# 01 — Proposal Summary (source: `pdc-project-proposal.pdf`)

## Project
- **Title:** GPT-2 Transformer Inference Engine from Scratch in CUDA C++
- **Course:** Parallel and Distributed Computing (PDC) — Instructor: Dr. Ghufran
- **Goal:** Inference engine for OpenAI's pretrained GPT-2 in CUDA C++, **no deep-learning frameworks**.
  Every transformer layer runs as **our own GPU kernels**. Loads pretrained weights, takes a text prompt,
  generates text. Speed measured against CPU (serial + OpenMP) and PyTorch.

## Team
| ID | Name | Owns |
|---|---|---|
| 23K-0705 | Saad Hussain | F3 matmul (+cuBLAS comparison), F5 attention & softmax, F6 KV cache + generation loop |
| 23K-0924 | Shayan Mustafa | F4 element-wise & normalization, F7 sampling, F8 CPU serial & OpenMP baselines |
| 23K-0862 | Syed Farhan Ali | F1 weight export & loader, F2 tokenization, F9 verification harness |
| All | — | F10 benchmarking/profiling, report, demo |

## Model & tools (as stated)
- **Primary model:** GPT-2 Small — 124M params, 12 layers, 12 heads, d_model 768, context 1024, vocab 50,257.
- Dimensions **read from a config file** → same engine runs GPT-2 Medium / Large / XL (scaling experiments).
- **Tools:** CUDA C++ (nvcc), C++17, OpenMP, Nsight Systems / Nsight Compute.
- **Python** (PyTorch, HF `transformers`, `tiktoken`) "used only for weight export, tokenization and correctness checks".
- **Hardware:** "NVIDIA RTX 4000 (20 GB)" FYP lab machines → verified as **RTX 4000 Ada Generation** (see 02-environment.md).

## Functional items
| ID | Item | Proposal text (condensed) |
|---|---|---|
| F1 | Weight export & loading | Python exports HF GPT-2 weights to a binary file; C++ loader copies them to GPU |
| F2 | Tokenization | Prompt → token IDs, output → text, using `tiktoken` |
| F3 | Matmul kernels | Naive kernel, then tiled shared-memory kernel; cuBLAS only as performance reference |
| F4 | Element-wise & norm | Token + positional embedding, LayerNorm, GELU, bias add, residual add |
| F5 | Attention | QKV projection, causal masked scaled dot-product attention across heads, softmax via parallel reduction |
| F6 | KV cache & generation | Cache past K/V; separate prefill (prompt) and decode (one token/step) paths |
| F7 | Sampling on GPU | Greedy, temperature, top-k |
| F8 | CPU baselines | Single-threaded C++ and OpenMP versions of the full forward pass |
| F9 | Correctness | Compare each layer's output and final logits against PyTorch GPT-2 |
| F10 | Performance eval | tok/s, prefill + per-token latency, per-kernel time breakdown, achieved mem bandwidth vs peak, speedup vs CPU, comparison with PyTorch, scaling across GPT-2 sizes |

## Timeline (9 weeks)
| Week | Deliverables |
|---|---|
| 1 | Environment setup; F1 weight export + loader; F2 tokenization |
| 2 | F8 CPU serial reference forward pass; F9 PyTorch verification harness |
| 3 | F3 naive matmul; F4 element-wise + normalization kernels |
| 4 | F5 attention + softmax; full forward pass verified vs PyTorch |
| 5 | F6 KV cache + generation loop; F7 sampling; end-to-end text generation |
| 6 | Optimization: tiled shared-mem matmul, optimized reductions; F8 OpenMP baseline |
| 7 | Nsight profiling; per-kernel analysis; further optimization (F10) |
| 8 | Benchmarks vs CPU + PyTorch; scaling runs Medium/Large/XL (F10) |
| 9 | Final report, results analysis, demo, presentation |

**Short-term milestone (end of Week 3):** weights on GPU, prompt tokenized, naive kernels for all
non-attention layers matching PyTorch outputs.

## References cited
Vaswani 2017 (Attention Is All You Need); Radford 2019 (GPT-2); Hwu/Kirk/El Hajj PMPP 4th ed.;
NVIDIA CUDA C++ Programming Guide; Pope et al. 2023 (Efficiently Scaling Transformer Inference);
HF GPT-2 model card; Karpathy `llm.c`.

---

## GPT-2 reference facts (from the HF `transformers` GPT-2 implementation; needed for correctness)
- **Pre-LayerNorm** blocks: `x = x + attn(ln_1(x))`, `x = x + mlp(ln_2(x))`, then final `ln_f`.
- LayerNorm epsilon = **1e-5**.
- Activation = **`gelu_new`** (tanh approximation): `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`.
- Attention scale = `1/√(head_dim)`; head_dim = 64 for all four sizes.
- HF uses `Conv1D` layers → weights stored as **[in_features, out_features]** (transposed vs `nn.Linear`).
- `c_attn` is a fused QKV projection: weight `[d, 3d]`, bias `[3d]`, output split as Q | K | V.
- MLP: `c_fc` `[d, 4d]` → GELU → `c_proj` `[4d, d]`.
- **Tied weights:** LM head = `wte` (token embedding) transposed; no separate LM-head tensor needed.
- Positional embedding `wpe`: `[1024, d]`. Token embedding `wte`: `[50257, d]`.
- Pretrained weights are **FP32**.

| Model | Params | Layers | Heads | d_model | FP32 weights (approx.) | KV cache @1024 tokens, FP32 |
|---|---|---|---|---|---|---|
| Small | 124M | 12 | 12 | 768 | ~0.5 GB | ~75 MB |
| Medium | 355M | 24 | 16 | 1024 | ~1.4 GB | ~200 MB |
| Large | 774M | 36 | 20 | 1280 | ~3.1 GB | ~380 MB |
| XL | 1558M | 48 | 25 | 1600 | ~6.2 GB | ~630 MB |

KV cache size = 2 (K,V) × layers × 1024 × d_model × 4 bytes. All sizes fit in 20 GB.
