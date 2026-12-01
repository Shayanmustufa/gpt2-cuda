# 04 — Decisions Log

Answers to `03-open-questions.md` plus later design decisions. Newest entries at the bottom of each table.

## Answers to the open questions

| ID | Date | Decision | Reason / notes |
|---|---|---|---|
| Q1 | 2026-11-17 | **Implement the whole engine (F1–F10)** in one repo, organized by owner (Saad: F3/F5/F6, Shayan: F4/F7/F8, Farhan: F1/F2/F9). Every source file names its owner in its header | Each member can explain and present their own part |
| Q2 | 2026-11-17 | **No deadline tracking.** Phases follow the proposal's 9-week order, without dates | User instruction |
| Q3 | 2026-11-17 | **llm.c is a design reference only.** All kernels and code are written by us; cite llm.c in the report | Academic integrity |
| Q4 | 2026-11-17 | `git init` in `D:\PDC_PROJECT`; `.gitignore` excludes models, caches, venv, installers, build output. No remote yet; commits only when asked | Default accepted |
| Q5 | 2026-11-17 | ~~WSL2~~ → **Native Windows**: CUDA 12.8.0 toolkit + Nsight Systems + Nsight Compute installed on Windows. Host compiler = **MSVC 14.44** (the VS 2022 v143 toolset, installed inside VS Build Tools 2026), selected with `vcvars64.bat -vcvars_ver=14.44` | User has rights to install apps; nvcc 12.8 officially supports MSVC 14.44 but not 14.50 |
| Q6 | 2026-11-17 | **Build and run only on this PC** (Windows 11, RTX 4000 Ada). No cross-platform requirement. CMake + Ninja come from the project venv | User instruction |
| Q7 | 2026-11-17 | **Option A:** registry `HKLM\SYSTEM\CurrentControlSet\Services\nvlddmkm\Global\NVTweak\RmProfilingAdminOnly = 0` (DWORD) set via one elevated command. Same effect as NVIDIA Control Panel → Developer → "Allow access to the GPU performance counters to all users". **Takes effect after a reboot** | Lets Nsight Compute profile without admin from then on |
| Q8 | 2026-11-17 | **Everything lives in `D:\PDC_PROJECT`**: code, docs, models (`models/`), HF cache (`cache/hf`), pip cache (`cache/pip`), Python venv (`.venv`), installers (`tools/installers`). The old C: folder only holds a `MOVED_TO_D.txt` pointer | User instruction. Exception: CUDA/Nsight install to `C:\Program Files` (installer default) |
| Q9 | 2026-11-17 | **FP32 for everything required.** FP16 (weights + KV cache, FP32 accumulation) is an optional stretch goal in the optimization phase | Pretrained weights are FP32; matches PyTorch reference exactly |
| Q10 | 2026-11-17 | **Standard tolerances**: see "Correctness criteria" below | User asked for the standard approach |
| Q11 | 2026-11-17 | GELU = tanh approximation (`gelu_new`), exactly as HF GPT-2 | Required to match PyTorch |
| Q12 | 2026-11-17 | Config lives in a **fixed binary header** at the start of each weight file (no JSON parser in C++). A readable `<name>.config.txt` is written next to it | Default accepted |
| Q13 | 2026-11-17 | One weight file per size: `models/bin/gpt2-{small,medium,large,xl}.bin`; one shared tokenizer file `models/bin/gpt2-tokenizer.bin` | Default accepted |
| Q14 | 2026-11-17 | ~~Py encode / C++ decode~~ → **Tokenization fully in C++**: GPT-2 byte-level BPE **encoder + decoder** in C++, including GPT-2's regex pre-tokenizer written by hand. Python only **exports** vocab + merges (+ Unicode letter/number tables) and **verifies** against tiktoken | User wants the whole system in C++ |
| Q15 | 2026-11-17 | cuBLAS is a runtime backend option (`--matmul cublas`), clearly reported as the reference, not our engine. TF32 is never enabled | Default accepted |
| Q16 | 2026-11-17 | **Dedicated GEMV kernel** (matrix × vector) for the decode path, counted under F3 | Decode is memory-bound with M=1; tiled GEMM doesn't help there |
| Q17 | 2026-11-17 | Attention: **unfused first** (QKᵀ → masked softmax with block reduction → ·V). A fused (online-softmax) kernel is a later optimization; both are kept for comparison | Default accepted |
| Q18 | 2026-11-17 | Kernel fusion allowed as an optimization; unfused versions kept so each gain can be measured | Default accepted |
| Q19 | 2026-11-17 | CUDA Graphs / streams = stretch goal | Default accepted |
| Q20 | 2026-11-17 | Batch size = 1 | Standard setting (user) |
| Q21 | 2026-11-17 | If prompt + max_new_tokens > n_ctx (1024): clamp generation and warn. No sliding window | Standard setting (user) |
| Q22 | 2026-11-17 | Sampling: greedy / temperature / top-k (default k=40, T=1.0); no top-p. **RNG on the host** (seeded 64-bit xorshift*), one uniform number per step passed to the GPU sampling kernel. The CPU baseline uses the same RNG, so the same seed gives the same tokens | Standard; deterministic and reproducible |
| Q23 | 2026-11-17 | **CPU baselines include the KV cache** and the full prefill + decode generation loop, mirroring the GPU structure | Fair tok/s comparison |
| Q24 | 2026-11-17 | CPU builds: MSVC `/O2 /arch:AVX2 /fp:precise`; OpenMP via `/openmp:llvm`. **Same source** for serial and OpenMP (serial = built without `/openmp`, so the pragmas are ignored). No hand-written intrinsics. Report thread scaling 1→28 | i7-14700 has AVX2 (no AVX-512); MSVC's default `/openmp` is only OpenMP 2.0 |
| Q25 | 2026-11-17 | PyTorch baseline = **HF `transformers` GPT-2, FP32, eager mode, same GPU, `use_cache=True`, greedy, TF32 disabled**, same prompt and lengths. An FP16 PyTorch run is added only if we do the FP16 stretch | Standard setting (user) |
| Q26 | 2026-11-17 | CPU serial + OpenMP on Small and Medium; GPU engine + PyTorch on all four sizes | Default accepted |
| Q27 | 2026-11-17 | Benchmarks: prompt lengths {16, 128, 512}, 128 new tokens, 3 warm-up + 10 timed runs, report median (and p90); GPU timing with CUDA events | Default accepted |
| Q28 | 2026-11-17 | Bandwidth: analytic (bytes read ÷ time) plus Nsight Compute DRAM throughput; peak = measured `bandwidthTest` value, alongside the spec-sheet value | Default accepted |
| Q29 | 2026-11-17 | Demo = CLI `gpt2.exe` that streams text as it's generated and prints stats at the end | Default accepted |
| Q30 | 2026-11-17 | Report in LaTeX; drafted in the final phase | Default accepted |

## Correctness criteria (Q10) — "standard" FP32 tolerances
The check is `|ours − ref| ≤ atol + rtol·|ref|` elementwise. We also report max abs error and max rel error for every tensor.

| Test | Reference | atol | rtol | Notes |
|---|---|---|---|---|
| Element-wise kernels (embedding, bias, residual, GELU) vs CPU reference | our CPU code, same inputs | 1e-5 | 1.3e-6 | PyTorch's default `assert_close` float32 tolerances |
| Reductions / matmul / attention kernels vs CPU reference | our CPU code, same inputs | 1e-4 | 1e-4 | Summation order differs |
| Per-layer activations + final logits vs PyTorch | HF GPT-2 FP32, TF32 off | 1e-3 | 1e-3 | **+ stol 1e-5 × max\|ref\| of the tensor (decision D7, 2026-11-19)**. Error accumulates over layers; GPT-2's residual stream has a few very large channels |
| End-to-end greedy decode | HF `generate`, greedy | — | — | First 64 generated tokens identical on 5 fixed prompts. A mismatch is acceptable only at a near-tie (top-2 logit gap < 1e-3) |
| Tokenizer | `tiktoken` `gpt2` encoding | — | — | Exactly identical IDs on a test corpus (ASCII, Unicode, emoji, whitespace runs, contractions, digits); decode(encode(x)) == x |
| FP16 stretch path | HF FP32 | 1e-2 | 1e-2 | Plus ≥ 99% top-1 agreement on next-token predictions |

## Design decisions (made during planning)
| ID | Date | Decision | Reason |
|---|---|---|---|
| D1 | 2026-11-17 | Weight matrices keep HF's **[in, out] row-major** layout, so every linear layer is the textbook `C[M,N] = A[M,K]·B[K,N]` (PMPP-style) | One GEMM layout for all kernels; GEMV over [in,out] has naturally coalesced reads |
| D2 | 2026-11-17 | LM head: at load time the loader builds a **transposed copy of `wte`** ([d, V]) on the GPU using our own shared-memory **transpose kernel**, so the LM head is also an NN matmul. Costs +154 MB (Small) / +321 MB (XL) | Keeps one matmul layout; the transpose kernel is itself a useful PDC example |
| D3 | 2026-11-17 | KV cache layout per layer: `K,V: [n_head, n_ctx, head_dim]`, preallocated for n_ctx | Contiguous per-head reads in attention; no reallocation during generation |
| D4 | 2026-11-17 | Prefill computes logits **only for the last position** (full-sequence logits only in `--dump`/verify mode) | Standard; avoids a [T × 50257] matmul that isn't needed |
| D5 | 2026-11-17 | Executables: `gpt2.exe` (GPU), `gpt2_cpu.exe` (serial), `gpt2_cpu_omp.exe` (OpenMP), plus test and micro-benchmark executables | Keeps OpenMP flags separate from the serial build |
| D6 | 2026-11-17 | Unicode letter/number/whitespace tables for the C++ pre-tokenizer are generated once by a Python script from `unicodedata` and committed as a C++ `.inc` file | No ICU dependency; tiktoken matching is verified by tests |
| D7 | 2026-11-19 | **Scale-aware per-layer tolerance (user decision):** `\|ours − ref\| ≤ 1e-3 + 1e-3·\|ref\| + 1e-5·max\|ref_tensor\|` (`verify/compare.py --stol`). Logits/top-1/greedy checks unchanged | In Phase 3, 1 of 259,072 values (Medium, long prompt, `L23.fcproj`) failed the old rule at 1.10×. It is a sum of 4,096 terms that cancel ~10,000× (value −0.044, sum of \|terms\| 446). The kernel's own error (2.4e-4) was the same size as PyTorch's own (1.6e-4); the gap was inherited input error. With D7 the worst ratio over all dumps is 0.28 |
| D8 | 2026-11-19 | Bias add is a separate F4 kernel after each matmul (not fused) in the baseline; fusing it into the matmul epilogue is a measured Phase-7 optimization | Matches the proposal's F4 list; makes the fusion speedup measurable |
| D9 | 2026-11-19 | `kernels::matmul()` dispatches M == 1 to the GEMV kernel automatically (decode path) | One call site in the engine; the GEMV kernel is still testable on its own |
| D10 | 2026-11-19 | **Scope of "same seed ⇒ same tokens" (Q22) clarified:** guaranteed **exactly at the sampler level** (identical logits ⇒ identical token; 3,200/3,200 in `test_sampling.exe`). End to end, CPU and GPU logits differ by ~1e-4, so a sample can flip to the **neighbouring token id** when u falls on a CDF boundary. With top-k 40 this never happened (15/15 identical); with the full 50,257-token vocabulary it happens in ~half of 64-token runs (8/15 identical; every divergence was a neighbour id, \|Δid\| ≤ 3). Greedy decoding is unaffected | Inherent to FP32 summation-order differences, not a bug; documented instead of "fixed" |
| D11 | 2026-11-19 | GPU top-k uses an exact **radix select** on 64-bit keys `(monotonic(logit) << 32) \| (2³²−1−id)`, so ties break exactly like the CPU (lowest id first); softmax sums + CDF scan in **double** on the GPU | Bit-identical choices to the CPU sampler for identical logits |
| D12 | 2026-11-19 | `src/apps/cli_runner.h`: one shared main-program path (tokenize → dump or generate → stats/JSON) for `gpt2.exe` and `gpt2_cpu*.exe` | Both CLIs behave identically; only the backend differs |
| D13 | 2026-11-19 | GPU default `--matmul tiled_reg` (64×64 block / 4×4 register-tiled GEMM + split-K GEMV). `naive`, `tiled`, `cublas` remain selectable for comparisons | Fastest of our own kernels (decode within 2–5% of cuBLAS) |
| D14 | 2026-11-19 | `GpuModel::warmup()` at construction runs the GEMM path, the GEMV path and both samplers once, then resets | Lazy CUDA module loading + cuBLAS init otherwise land in the first timed prefill (cuBLAS: 52.9 → 8.5 ms) |
| D15 | 2026-11-19 | CPU ops: OpenMP loops only distribute tasks; each task body is a `__declspec(noinline)` helper. Decode matmul tiles are narrowed only when multiple threads exist (serial keeps 256-column tiles); matmul uses `schedule(dynamic,1)` | MSVC does not vectorize loops inside outlined OpenMP regions (C5002 reason 501). Narrow strips in the serial build cost 40% (bad prefetching) |
| D16 | 2026-11-19 | Benchmark methodology: kernel micro-benchmarks time batches of 20 launches with the weight operand rotating over ≥ 160 MB (L2-cold); end-to-end uses median decode step of a warm process; CPU scaling = best of N runs | Reproduces real inference (weights stream from DRAM); avoids launch-latency and cache artifacts |

| D17 | 2026-11-30 | Defaults: `--matmul tiled_regk` (128×128 tile, 8×8 register tile, K-sliced), `--attention fused` (online softmax), fused bias/GELU/residual epilogues. All earlier variants stay selectable (`--matmul tiled_reg --attention unfused --no-fuse` = Phase 6) | Measured ablation (07-results-log 7.1). Supersedes D13 |
| D18 | 2026-11-30 | Dump mode with fused epilogues does not produce `.fc/.attnproj/.fcproj` (they never exist); `check_layers.py --fused` skips and reports them; `--no-fuse` produces all tensors | Full coverage kept via `--no-fuse`; fused epilogues are unit-tested bit-identical |
| D19 | 2026-11-30 | Performance comparisons must be re-measured in one session with interleaved variants and a reported spread (`bench/ablation.py`) | Driver changed 571.59 → 596.71 between phases |
| D23 | 2026-12-01 | Final benchmarks: pin to P-cores, wait for GPU < 45 W, flag p90 > 1.10 x median, never rerun selectively; token check against PyTorch in every row | nvidia-smi utilization is misleading at idle clocks (25-40% for the desktop alone); core placement changed PyTorch by 2.2x |
| D22 | 2026-11-30 | **FP16 storage is opt-in** (`--dtype fp16` or `fp16w`), FP32 stays the default. It passes top-1 ≥ 99% but fails the 1e-2 per-layer limit, which was **not** loosened | 07-results-log 7.8 |
| D21 | 2026-11-30 | ncu reports use `--cache-control none` and are cross-checked with Nsight Systems; kernels that consume freshly written data are flagged unreliable | Replay/flush artifacts of up to 3× |
| D20 | 2026-11-30 | `check_generation.py` frees the HF model before running our exe | XL + HF together exceeded the Windows commit limit while a WSL VM held 9.7 GB |

## Open items (need the user)
- ~~Nsight Compute blocked~~: working again since 2026-11-30 without elevation, after the user acted on the admin-side steps (exact cause not established; registry value was already 0).
- ~~FP16 stretch~~: done 2026-11-30 (D22).
- Review/approve `05-plan.md` and `06-phases.md` before Phase 0 code (build skeleton) starts.
- ~~Reboot + re-test `ncu`~~ — done 2026-11-17, counters accessible.
