# 05 — Implementation Plan (APPROVED 2026-11-17)

Builds on `01-proposal-summary.md` (what) and `04-decisions.md` (choices). Phase details are in `06-phases.md`.

## 1. System overview

```
             (Python, offline, once)                         (C++ / CUDA, runtime)
 HF safetensors ──► tools/export_weights.py ──► models/bin/gpt2-<size>.bin ──┐
 vocab.json+merges ► tools/export_tokenizer.py ► models/bin/gpt2-tokenizer.bin ┤
                                                                               ▼
  "prompt text" ──► [C++ BPE encoder] ──► token ids ──► [Engine: prefill] ──► logits ──► [sampler] ─► id
                                                          ▲      │ KV cache                         │
                                                          └──────┴──── [Engine: decode, 1 tok] ◄────┘
                                                                                                    │
                                          streamed text ◄── [C++ BPE decoder] ◄─────────────────────┘
```

There are three interchangeable **backends** with the same structure and the same tokenizer/sampler RNG:
`gpu` (our CUDA kernels; matmul switchable: naive / tiled / cuBLAS), `cpu` serial, `cpu` OpenMP.

## 2. Repository layout (`D:\PDC_PROJECT`)

```
CMakeLists.txt            top-level build (CUDA arch sm_89, MSVC 14.44 host compiler)
build.ps1                 one-command build: loads vcvars 14.44, runs CMake+Ninja from .venv
docs/                     facts, decisions, plan, phases (this folder)
models/hf/gpt2-*/         downloaded HF checkpoints            (git-ignored)
models/bin/               exported .bin files                  (git-ignored)
tools/                    download_models.py, export_weights.py, export_tokenizer.py, gen_unicode_tables.py
src/
  common/                 [Farhan] config.h, cuda_check.h, timer.h, rng.h, args.h
  loader/                 [Farhan F1] weights.h/.cpp (host read + GPU upload), transpose kernel
  tokenizer/              [Farhan F2] bpe.h/.cpp, pretokenize.cpp, unicode_tables.inc
  kernels/
    matmul.cu             [Saad F3]   naive GEMM, tiled GEMM, GEMV, cuBLAS wrapper
    attention.cu          [Saad F5]   QKᵀ scores, causal masked softmax (reduction), ·V, fused variant
    embedding.cu          [Shayan F4] token + positional embedding
    elementwise.cu        [Shayan F4] bias add, residual add, GELU (+ fused variants later)
    layernorm.cu          [Shayan F4] LayerNorm (block reduction → warp-shuffle version)
    sampling.cu           [Shayan F7] greedy argmax, temperature, top-k selection + sampling
  engine/                 [Saad F6] model.h/.cu: buffers, KV cache, prefill(), decode_step(), generate()
  cpu/                    [Shayan F8] cpu_model.h/.cpp: full forward + KV cache (serial / OpenMP from one source)
  apps/
    gpt2_main.cpp         CLI demo (GPU)            → gpt2.exe
    gpt2_cpu_main.cpp     CLI (CPU)                 → gpt2_cpu.exe, gpt2_cpu_omp.exe
    bench_matmul.cu       matmul micro-benchmark    → bench_matmul.exe
tests/                    [Farhan F9] test_kernels.cu (GPU vs CPU ref), test_tokenizer (vs tiktoken dumps)
verify/                   [Farhan F9] dump_reference.py (PyTorch per-layer dumps), compare.py
bench/                    [All F10] run_benchmarks.py, pytorch_baseline.py, plots.py, results/
report/                   [All] LaTeX report + figures
```

Every source file starts with `// Owner: <name> (F#)` so each member can present their part.

## 3. File formats

### 3.1 Weight file `gpt2-<size>.bin` (little-endian)
- **Header: 256 × int32 (1 KB)**: `[0]` magic `0x47505432` ("GPT2"), `[1]` version = 1, `[2]` n_layer, `[3]` n_head,
  `[4]` d_model, `[5]` n_ctx, `[6]` vocab_size, `[7]` dtype (0 = fp32), `[8]` total param count (low 32 bits), `[9]` high 32 bits,
  `[10]` LayerNorm epsilon as float32 bits; rest zero.
- **Payload**: FP32 tensors packed in this exact order (shapes for d = d_model, L = n_layer, V = vocab, C = n_ctx):
  `wte[V,d]`, `wpe[C,d]`, then for each of the L layers:
  `ln1_w[d] ln1_b[d] attn_w[d,3d] attn_b[3d] attnproj_w[d,d] attnproj_b[d] ln2_w[d] ln2_b[d] fc_w[d,4d] fc_b[4d] fcproj_w[4d,d] fcproj_b[d]`,
  then `lnf_w[d] lnf_b[d]`. Weights are in HF Conv1D **[in, out]** layout (D1).
- The C++ loader computes every offset from the header and checks the total file size; on mismatch it refuses to load.

### 3.2 Tokenizer file `gpt2-tokenizer.bin`
- Header: magic `"BPE2"`, version, vocab_size (50257), n_merges (50000), eot_id (50256).
- Vocab: for each id, `uint8 len` + raw **bytes** (GPT-2's byte↔unicode remapping undone at export, so C++ works on bytes only).
- Merges: `n_merges × (int32 left_id, int32 right_id)` in rank order. Each merge's result token id is computed by the exporter and stored as a third int32.

### 3.3 Debug/verification dumps
Raw FP32 `.bin` per tensor plus a `manifest.txt` (name, shape). Names are shared between `verify/dump_reference.py`
(PyTorch forward hooks) and the C++ `--dump <dir>` mode: `emb`, `L{i}.ln1`, `L{i}.qkv`, `L{i}.attn`, `L{i}.attnproj`,
`L{i}.res1`, `L{i}.ln2`, `L{i}.fc`, `L{i}.gelu`, `L{i}.fcproj`, `L{i}.out`, `lnf`, `logits`.

## 4. Engine design

### 4.1 Forward pass (per layer, pre-LN)
```
x   = wte[ids] + wpe[pos]                          (embedding kernel)
for l in layers:
  h   = LayerNorm(x; ln1)                          (layernorm kernel)
  qkv = h · attn_w + attn_b                        (matmul / GEMV + bias)
  a   = CausalSelfAttention(qkv, KVcache[l])       (attention kernels; writes K,V into cache)
  x   = x + (a · attnproj_w + attnproj_b)          (matmul + bias + residual)
  h   = LayerNorm(x; ln2)
  f   = GELU(h · fc_w + fc_b)                      (matmul + bias + gelu)
  x   = x + (f · fcproj_w + fcproj_b)
x = LayerNorm(x; lnf);  logits = x_last · wteᵀ     (LM head via transposed wte copy, D2)
```

### 4.2 Prefill vs decode (F6)
- **Prefill** (T prompt tokens): GEMM kernels with M = T; attention over a T×T causal score matrix; K/V for all T positions written to the cache.
- **Decode** (1 token at position t): **GEMV** kernels (M = 1); attention for one query against cache rows 0..t; K/V for row t appended.
- GPU memory: weights + transposed wte + KV cache (preallocated, D3) + activation buffers sized for T = n_ctx, all allocated once at startup.

### 4.3 Kernel roadmap (baseline → optimized)
| Kernel | Baseline (correctness phase) | Optimized (optimization phases) |
|---|---|---|
| GEMM | naive: 1 thread / output element | tiled shared-memory (PMPP), then register tiling (thread coarsening) |
| GEMV (decode) | 1 thread / output column (coalesced over [in,out]) | split-K across warps + vectorized `float4` loads |
| LayerNorm | 1 block / row, shared-memory tree reduction | warp-shuffle reduction, single pass (Welford) |
| Softmax | 1 block / row, shared-mem max + sum reductions | warp-shuffle; then fused online-softmax attention |
| Attention | unfused: scores → softmax → ·V | fused kernel (QKᵀ + online softmax + ·V), no T×T buffer |
| Element-wise | separate bias / residual / GELU kernels | fused bias+GELU, bias+residual, matmul epilogues |
| Sampling | greedy: block argmax; top-k: single-block selection | radix-select threshold for top-k |
| Launch overhead | — | CUDA Graph for the decode step (stretch) |
| Precision | FP32 | FP16 weights + KV, FP32 accumulate (stretch) |

### 4.4 CPU baselines (F8)
- Same structure and same weight/tokenizer files; plain loops written for cache-friendly access (i-k-j matmul order so the compiler can auto-vectorize).
- OpenMP: `parallel for` over output rows/columns in matmul and GEMV, over heads in attention, over rows in LayerNorm/element-wise.
- The serial CPU forward is also the **reference implementation** for GPU kernel unit tests.

### 4.5 CLI
```
gpt2.exe --model models/bin/gpt2-small.bin --prompt "Once upon a time" --max-new 100
         [--temperature 0.8] [--top-k 40] [--greedy] [--seed 42]
         [--matmul naive|tiled|cublas] [--attention unfused|fused]
         [--bench] [--profile] [--dump <dir>]
```
Streams decoded text token-by-token. At the end it prints prefill ms, ms/token and tok/s.
`--profile` prints a per-kernel time breakdown (CUDA events). `--bench` outputs a JSON line for the benchmark scripts.

## 5. Verification strategy (F9)
1. **Tokenizer:** C++ encode/decode vs tiktoken on a test corpus → exact match (criteria in `04-decisions.md`).
2. **Loader:** checksum each tensor in C++ vs Python (sum, first/last values).
3. **Kernel unit tests:** every GPU kernel vs the CPU reference on random inputs and real shapes.
4. **Layer-by-layer:** `--dump` vs `verify/dump_reference.py`, run through `compare.py` → PASS/FAIL table with max errors.
5. **End-to-end:** greedy generation token-identical to HF `generate`, and GPU == CPU for the same seed.
6. Re-run 3–5 after every optimization (regression check).

## 6. Performance evaluation (F10)
- Metrics: prefill latency, per-token decode latency, tok/s, per-kernel breakdown, achieved bandwidth (analytic + Nsight Compute)
  vs measured peak, speedups (GPU vs CPU serial / OpenMP / PyTorch), OpenMP thread scaling, GPT-2 size scaling.
- Protocol: prompt lengths {16, 128, 512}, 128 new tokens, 3 warm-up + 10 timed runs, median + p90 (Q27).
- Tools: CUDA events (in-engine), Nsight Systems (timeline, launch overhead), Nsight Compute (per-kernel DRAM throughput, occupancy, roofline).
- Output: `bench/results/*.csv` + plots → used directly in the report.

## 7. Risks & mitigations
| Risk | Mitigation |
|---|---|
| Tokenizer pre-tokenizer edge cases (Unicode, `\s+(?!\S)`) | Large differential test vs tiktoken; Unicode tables generated from data, not hand-typed |
| Silent numerical bugs | Layer-by-layer dumps from day one; CPU reference written before GPU kernels |
| nvcc 12.8 + VS 2026 environment issues | Pin MSVC 14.44 via `-vcvars_ver`; `build.ps1` sets everything up |
| Nsight Compute needs performance-counter permission | Q7 (registry flag or elevated runs); CUDA-event timing works regardless |
| C: drive nearly full | Everything project-related on D: |
| XL on CPU too slow | CPU baselines only on Small/Medium (Q26) |
