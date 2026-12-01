# 06 — Phases (APPROVED 2026-11-17)

Phases follow the proposal's 9-week order, with Phase 0 added for setup. No dates (Q2).
Each phase ends with its **acceptance checks** passing. **Live status + results are in `progress.md`.**
Status: ⬜ not started · 🟨 in progress · ✅ done

| Phase | Proposal week | Content | Owner(s) | Status |
|---|---|---|---|---|
| 0 | (setup) | Toolchain, repo skeleton, build system | — | ✅ |
| 1 | 1 | F1 weight export + loader, F2 C++ tokenizer | Farhan | ✅ |
| 2 | 2 | F8 CPU serial full model (+KV cache, generation), F9 verification harness | Shayan, Farhan | ✅ |
| 3 | 3 | F3 naive GEMM + GEMV, F4 kernels, transpose; **short-term milestone** | Saad, Shayan | ✅ |
| 4 | 4 | F5 attention + softmax; full GPU forward verified | Saad | ✅ |
| 5 | 5 | F6 KV cache + prefill/decode, F7 sampling, CLI → end-to-end generation | Saad, Shayan | ✅ |
| 6 | 6 | Optimization I: tiled GEMM, better GEMV, warp-shuffle reductions, cuBLAS switch; F8 OpenMP | Saad, Shayan | ✅ |
| 7 | 7 | Profiling (Nsight) + Optimization II: fusion, fused attention; stretch: CUDA Graphs, FP16 | All | ✅ (stretch: FP16 done, fails the 1e-2 layer limit, opt-in; CUDA Graphs skipped) |
| 8 | 8 | Benchmarks vs CPU / PyTorch; scaling across sizes; plots | All | ✅ |
| 9 | 9 | LaTeX report (demo script and presentation dropped by the user, 2026-12-01) | All | ✅ |

---

## Phase 0 — Environment & skeleton
**Deliverables**
- CUDA 12.8 toolkit, Nsight Systems, Nsight Compute installed; `deviceQuery` + `bandwidthTest` results recorded in `02-environment.md`.
- Python venv `.venv` with torch, transformers, tiktoken; all GPT-2 checkpoints in `models/hf/`.
- `git init` + `.gitignore`; directory layout from `05-plan.md` §2.
- `CMakeLists.txt` + `build.ps1`; a tiny CUDA "hello" target and `cuda_check.h` error macros.

**Acceptance:** `.\build.ps1` builds from a fresh shell; the hello kernel runs on the RTX 4000 Ada; the measured bandwidth is recorded.

**Progress (2026-11-17)**
- ✅ CUDA 12.8.0 + Nsight Systems 2024.6.2 + Nsight Compute 2025.1.0 installed; deviceQuery/bandwidthTest recorded (302 GB/s measured)
- ✅ nvcc + MSVC 14.44 + cuBLAS + OpenMP smoke test passed (scratch test, not in repo)
- ✅ `.venv` (transformers 5.23.0, tiktoken 0.14.0, CMake, Ninja); all 4 GPT-2 checkpoints in `models/hf/`
- ✅ `git init` + `.gitignore`
- ⬜ Directory layout, `CMakeLists.txt`, `build.ps1`, `cuda_check.h`, hello target
- ✅ Nsight Compute counters accessible without admin (Q7 option A + reboot; `ncu` re-test passed 2026-11-17)

## Phase 1 — Weights & tokenizer (F1, F2)
**Deliverables**
- `tools/export_weights.py` → `models/bin/gpt2-{small,medium,large,xl}.bin` + `.config.txt` (format: `05-plan.md` §3.1).
- `src/loader/` reads the header, checks the file size, loads to host, uploads to GPU. Shared-memory transpose kernel builds `wteᵀ` (D2).
- `tools/export_tokenizer.py` → `gpt2-tokenizer.bin`; `tools/gen_unicode_tables.py` → `unicode_tables.inc`.
- `src/tokenizer/`: hand-written pre-tokenizer (GPT-2 pattern) + BPE merge loop (encode) + byte decode.
- `tests/test_tokenizer` + a Python script that generates expected IDs with tiktoken.

**Acceptance**
- Loader per-tensor checksums match Python for all 4 sizes.
- Tokenizer: IDs identical to tiktoken on the whole test corpus; round-trip decode is exact.

## Phase 2 — CPU reference model + verification harness (F8 serial, F9)
**Deliverables**
- `src/cpu/`: full forward (embedding, LayerNorm, linear, attention with KV cache, GELU, residual, LM head), prefill + decode, sampling with the shared RNG.
- `gpt2_cpu.exe` CLI generating text.
- `verify/dump_reference.py` (PyTorch hooks) + `verify/compare.py`; the C++ `--dump` mode.

**Acceptance**
- CPU per-layer activations + logits within 1e-3 of PyTorch (Small; spot-check Medium).
- Greedy CPU generation token-identical to HF for 64 tokens on 5 prompts.

## Phase 3 — First GPU kernels (F3 naive, F4) — *short-term milestone*
**Deliverables**
- `kernels/matmul.cu`: naive GEMM + naive GEMV; `bench_matmul.exe` skeleton.
- `kernels/embedding.cu`, `elementwise.cu` (bias, residual, GELU), `layernorm.cu` (shared-memory reduction).
- `tests/test_kernels.cu`: each kernel vs the CPU reference.
- GPU forward for all non-attention parts (attention temporarily runs on the CPU for an end-to-end comparison, or is checked via per-layer dumps).

**Acceptance (= proposal's Week-3 milestone)**
- Weights on GPU, prompt tokenized (in C++), all non-attention kernels within tolerance of the CPU reference and PyTorch dumps.

## Phase 4 — Attention (F5) + full GPU forward
**Deliverables**
- `kernels/attention.cu`: QKᵀ scaled scores, causal mask, row softmax via parallel reduction, ·V, head split/merge.
- Full GPU prefill forward with `--dump`.

**Acceptance:** all layer dumps + final logits within 1e-3 of PyTorch for Small, Medium, Large and XL.

## Phase 5 — KV cache, generation, sampling (F6, F7)
**Deliverables**
- `engine/`: KV cache (D3), `prefill()`, `decode_step()` (GEMV path), `generate()` loop with streaming detokenization.
- `kernels/sampling.cu`: greedy argmax, temperature, top-k + sampling with the host-provided uniform.
- `gpt2.exe` CLI (§4.5 of plan) with stats output.

**Acceptance**
- Greedy GPU generation token-identical to HF and to the CPU baseline (64 tokens × 5 prompts).
- Sampling: same seed gives the same output on GPU and CPU; the top-k empirical distribution matches the CPU on a fixed-logits test.
- Context-limit clamp works (Q21).

## Phase 6 — Optimization I + OpenMP (F3 tiled, F8 OpenMP)
**Deliverables**
- Tiled shared-memory GEMM (+ register tiling), optimized GEMV (split-K, `float4`), warp-shuffle LayerNorm/softmax.
- `--matmul cublas` backend; `bench_matmul.exe` comparing naive / tiled / cuBLAS across shapes.
- `gpt2_cpu_omp.exe`; thread-scaling run 1→28.

**Acceptance:** every optimized kernel passes the unit tests + end-to-end greedy test; measured speedups recorded in `docs/07-results-log.md`.

## Phase 7 — Profiling + Optimization II (F10)
**Deliverables**
- `--profile` per-kernel breakdown; Nsight Systems timelines; Nsight Compute reports for the top kernels.
- Fusions (bias+GELU, bias+residual, matmul epilogue), fused attention kernel.
- Stretch: CUDA Graph decode step; FP16 weights/KV path.

**Acceptance:** correctness suite still passes; before/after numbers for each optimization logged.

## Phase 8 — Benchmarks & scaling (F10)
**Deliverables**
- `bench/pytorch_baseline.py` (Q25 config), `bench/run_benchmarks.py` (Q27 protocol), `bench/plots.py`.
- Results for all backends × sizes × prompt lengths; bandwidth-utilization analysis vs the measured peak.

**Acceptance:** complete CSVs + plots in `bench/results/`; key numbers summarized in `docs/07-results-log.md`.

## Phase 9 — Report & demo
**Deliverables:** LaTeX report (`report/`). ~~Demo script, presentation outline~~ dropped by the user (2026-12-01); one shared report instead of per-member sections.

**Acceptance:** report compiles (no errors, no overfull lines).
