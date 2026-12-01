# Progress Log

Live status of the implementation. Phase definitions and acceptance criteria are in `06-phases.md`.
Status: ⬜ not started · 🟨 in progress · ✅ done · ⚠️ blocked

## Phase status
| Phase | Content | Status | Completed |
|---|---|---|---|
| 0 | Environment & build skeleton | ✅ | 2026-11-17 |
| 1 | F1 weights export + loader, F2 C++ tokenizer | ✅ | 2026-11-17 |
| 2 | F8 CPU serial model + F9 verification harness | ✅ | 2026-11-17 |
| 3 | F3 naive GEMM/GEMV + F4 kernels (short-term milestone) | ✅ | 2026-11-19 |
| 4 | F5 attention + full GPU forward | ✅ | 2026-11-19 |
| 5 | F6 KV cache + generation, F7 sampling, CLI | ✅ | 2026-11-19 |
| 6 | Optimization I + OpenMP | ✅ | 2026-11-19 |
| 7 | Profiling + Optimization II | ✅ (FP16 stretch done, opt-in; CUDA Graphs skipped) | 2026-11-30 |
| 8 | Benchmarks & scaling | ✅ | 2026-12-01 |
| 9 | Report (demo script + slides dropped by the user) | ✅ `report/main.pdf`, 8 pages | |

## How to build & run
```powershell
cd D:\PDC_PROJECT
.\build.ps1                 # Release build → build\Release\bin\
. .\env.ps1                 # (once per shell) MSVC 14.44 + CUDA + venv on PATH, needed to run the .exe files
.\build\Release\bin\smoke_test.exe
```

---

## Log

### 2026-11-17 — Phase 0 complete
- `env.ps1`: imports the MSVC **14.44** environment (via `vcvars64.bat -vcvars_ver=14.44`), puts CUDA 12.8 + `.venv\Scripts` on PATH, sets `HF_HOME`/`PIP_CACHE_DIR` to `cache\`. Idempotent.
- `build.ps1`: configures CMake + Ninja (both from the venv) into `build\<Config>`, then builds. Flags: `-Config`, `-Clean`, `-Target`.
- `CMakeLists.txt`: C++17/CUDA 17, `sm_89`, MSVC `/O2 /arch:AVX2 /fp:precise /utf-8`, no fast-math on CUDA, `-lineinfo` for Nsight source view.
- `src/common/cuda_check.h` (`CUDA_CHECK`, `CUDA_CHECK_LAST`, `CUBLAS_CHECK`), `src/common/timer.h`.
- `smoke_test.exe`: prints device properties (48 SMs, 40 MB L2, 99 KB opt-in smem/block, 360 GB/s theoretical) and passes `vector_add`.
- **Issue found + fixed:** `CMAKE_CUDA_ARCHITECTURES` must be set *before* `project()`, otherwise CMake silently compiles for `sm_52`. Verified with `cuobjdump --list-elf` → `smoke_test.sm_89.cubin`.

### 2026-11-17 — Phase 1 complete (F1 weights, F2 tokenizer)
**Files**
| File | Owner | Purpose |
|---|---|---|
| `tools/export_weights.py` | Farhan F1 | HF safetensors → `models/bin/gpt2-{small,medium,large,xl}.bin` + `.config.txt` + `.checksums.txt` |
| `src/common/model_config.h` | Farhan F1 | `ModelConfig` (from the file header) |
| `src/loader/weights.{h,cpp}` | Farhan F1 | header validation, `param_layout`, `bind_params`, host loader |
| `src/loader/device_weights.{h,cu}` | Farhan F1 | GPU loader: double-buffered pinned staging; **tiled shared-memory transpose kernel** builds `wteᵀ` (D2) |
| `src/apps/inspect_weights.cpp` | Farhan F1 | loader verification tool |
| `tools/export_tokenizer.py` | Farhan F2 | vocab.json + merges.txt → `models/bin/gpt2-tokenizer.bin` (raw bytes, merge triples) |
| `tools/gen_unicode_tables.py` → `src/tokenizer/unicode_tables.inc` | Farhan F2 | `\p{L}` (648 ranges) / `\p{N}` (134 ranges), Unicode 14.0 |
| `src/tokenizer/pretokenize.cpp` | Farhan F2 | hand-written GPT-2 pre-tokenizer (regex semantics reproduced incl. `\s+(?!\S)` backtracking) |
| `src/tokenizer/tokenizer.{h,cpp}` | Farhan F2 | BPE encode/decode, `encode_with_special`, `Utf8Streamer` (no half-printed UTF-8 chars) |
| `src/common/cli_utf8.h` | shared | UTF-8 command-line args + console on Windows |
| `src/apps/tokenize_main.cpp` → `tokenize.exe` | Farhan F2 | encode/decode CLI |
| `tools/gen_tokenizer_cases.py`, `tests/test_tokenizer.cpp` | Farhan F2/F9 | tiktoken differential test |

**Verified facts**
- HF checkpoints: 160 tensors; `h.*.attn.bias` = causal-mask buffer (skipped); no LM-head tensor (tied to `wte`).
- **merge #i → token id 256+i for all 50,000 merges** ⇒ merge rank == merged token id (used by the C++ BPE).
- Param counts: Small 124,439,808 · Medium 354,823,168 · Large 774,030,080 · XL 1,557,611,200. Files 0.498 / 1.419 / 3.096 / 6.230 GB.
- Header word `[10]` = `ln_eps` as float bits (addition to plan §3.1).

**Acceptance results**
- Tokenizer vs tiktoken 0.14.0: **5,102 cases / 209,030 tokens → 0 encode, 0 decode mismatches** (edge cases, 20+ scripts, emoji/ZWJ, combining marks, White_Space vs `isspace` corner cases, docs + stdlib sources, 5k fuzz). Extra one-off fuzz: **100,000 cases / 2.77M tokens → 0 mismatches**. Encode speed ≈ 17–19 MB/s.
- Loader, all 4 sizes: per-tensor checksums 100% match; GPU round-trip bit-exact; `wteᵀ` transpose bit-exact.
- GPU memory incl. `wteᵀ`: Small 0.652 GB, Medium 1.625, Large 3.353, XL 6.552 GB.

**Observation:** D: is a 2 TB **HDD** (Seagate ST2000DM008), C: is NVMe. Cold model loads run at ~0.2 GB/s (XL ≈ 30 s); warm (OS file cache) loads reach 1.4–4.6 GB/s. Load time is excluded from all benchmarks, so this only affects startup.

### 2026-11-17 — Phase 2 complete (F8 CPU serial model, F9 verification harness)
**Files**
| File | Owner | Purpose |
|---|---|---|
| `src/cpu/cpu_ops.{h,cpp}` | Shayan F8 | embedding, LayerNorm (double two-pass), cache-blocked matmul (8×256 tiles), GELU (tanh), residual, causal attention + KV-cache append, tied LM head. `#pragma omp` already in place (ignored in the serial build) |
| `src/cpu/cpu_model.{h,cpp}` | Shayan F8 | `CpuModel`: full forward with KV cache; same path for prefill (T>1) and decode (T=1); `--dump` support |
| `src/cpu/cpu_sampler.{h,cpp}` | Shayan F7 | greedy / temperature / top-k reference sampler (semantics in `common/sampling_params.h`) |
| `src/common/rng.h`, `sampling_params.h` | Shayan F7 | host xorshift64* RNG; sampling semantics shared by CPU + GPU |
| `src/engine/backend.h`, `generate.{h,cpp}` | Saad F6 | `InferenceBackend` interface + backend-independent generation loop (timing, EOT stop, context clamp Q21) |
| `src/common/args.h`, `json_util.h`, `dump.h` | shared / Farhan F9 | CLI options, JSON result line, tensor dumper |
| `src/apps/gpt2_cpu_main.cpp` → `gpt2_cpu.exe` | Shayan F8 | CPU text generation CLI (streams UTF-8 text, `--json`, `--dump`) |
| `verify/prompts.json` | Farhan F9 | 5 fixed prompts: 4, 17, 24, 19 and 253 tokens |
| `verify/dump_reference.py` | Farhan F9 | HF FP32 (eager, TF32 off) per-layer dumps via forward hooks → `verify/ref/<size>/<prompt>/` |
| `verify/compare.py`, `check_layers.py` | Farhan F9 | tensor-by-tensor comparison (atol = rtol = 1e-3), top-1 agreement |
| `verify/check_generation.py` | Farhan F9 | greedy 64-token generation vs HF (with near-tie analysis) |

**Acceptance results**
- **Layer-by-layer vs PyTorch, Small:** 5/5 prompts, **123/123 tensors pass** each. Worst error ratio 0.153 (= 15% of tolerance). Logits max abs error ≤ 6.6e-4; top-1 agreement 100% of positions.
- **Medium spot-check (all 5 prompts):** 243/243 tensors pass each. Logits max abs error ≤ 6.7e-4; top-1 agreement 100%. Worst ratio **0.703** (L23.fcproj, 253-token prompt).
- **Greedy generation vs HF, Small:** 5/5 prompts **token-identical for 64 tokens** (smallest top-2 gap seen: 1.9e-3, "code" prompt).
- Sampling: same seed → identical tokens; different seed → different tokens. Context clamp: 1000-token prompt + 64 → 24 tokens with a warning.

**Serial CPU baseline (first numbers; i7-14700, 1 thread, 253-token prompt, 64 greedy tokens)**
| Model | Prefill | Decode |
|---|---|---|
| Small | 1,144 ms (221 tok/s) | 36.6 ms/tok (**27.3 tok/s**) |
| Medium | 4,644 ms (54 tok/s) | 90.2 ms/tok (**11.1 tok/s**) |

**Bug found + fixed:** the `--json` line printed the Windows model path unescaped (backslashes), which produced invalid JSON → added `json_util.h` with proper escaping.

**Risk noted for Phase 4:** error grows with depth (worst ratio 0.15 for Small vs 0.70 for Medium's last layer on the long prompt). Large/XL on the GPU may come close to the 1e-3 tolerance in the deepest layers; we'll watch this in Phase 4.

### 2026-11-19 — Phase 3 complete (F3 naive GEMM + GEMV, F4 kernels) — ✅ short-term milestone reached
**Files**
| File | Owner | Purpose |
|---|---|---|
| `src/kernels/matmul.{h,cu}` | Saad F3 | `matmul_naive` (1 thread/output, block 32×8, warp reads consecutive B columns), `gemv_naive` (1 thread/output column, decode path), `matmul()` dispatcher (M==1 → GEMV, D9), `MatmulImpl` enum (tiled/cuBLAS = Phase 6) |
| `src/kernels/elementwise.{h,cu}` | Shayan F4 | `embedding`, `bias_add`, `residual_add`, `gelu` (tanh) — grid-stride, coalesced |
| `src/kernels/layernorm.{h,cu}` | Shayan F4 | 1 block/row, two-pass mean/variance with **shared-memory tree reductions** |
| `tests/test_kernels.cu` → `test_kernels.exe` | Farhan F9 | each GPU kernel vs the CPU reference, real GPT-2 shapes (Small + XL) + odd sizes |
| `src/engine/gpu_model.{h,cu}` | Saad F6 | `GpuModel` backend: full forward on GPU, `--dump` support. **Attention = temporary CPU stand-in (host round-trip), replaced in Phase 4** |
| `src/apps/gpt2_main.cpp` → `gpt2.exe` | Saad F6 | GPU CLI (Phase 3: `--dump` only; generation in Phase 5) |
| `verify/compare.py` | Farhan F9 | + scale-aware term `--stol` (decision D7) |

**Acceptance results**
- **Unit tests: 28/28 pass.** Embedding, bias add, residual add: bit-exact. GELU max error 2.4e-7. LayerNorm (with huge outlier channels) max error 7.6e-6. Naive GEMM (8 shapes incl. LM head 8×768×50257, XL qkv) and GEMV (5 shapes) worst ratio 0.125.
- **GPU forward vs PyTorch (layer by layer):** Small 5/5 prompts 123/123 tensors; Medium 5/5 prompts 243/243 tensors. Worst ratio 0.284 (D7 rule). Logits max abs error ≤ 7.9e-4; **top-1 agreement 100% of positions**.
- **Milestone (end of Week 3):** weights on GPU (Small: 0.65 GB, 273 ms warm), prompt tokenized **in C++** (`--prompt-file`, 17 tokens = tiktoken), all non-attention kernels matching PyTorch → **met**.

**Tolerance issue → user decision D7.** Under the original element-wise rule, 1 of 259,072 values (Medium, long prompt, `L23.fcproj`) failed at 1.10×. Diagnosis: a 4,096-term sum with ~10,000× cancellation; the kernel's own error equals PyTorch's own; the deviation was inherited input error, and the logits were fine. The user chose the scale-aware rule (+1e-5·max|ref|). All CPU + GPU dumps re-checked under it: all pass.

**Gotcha (not a code bug):** in Windows PowerShell 5.1, `ConvertFrom-Json` on a JSON array returns it as one object, so `Where-Object` on it silently gives `$null`. An empty native-exe argument is then dropped. Use `--prompt-file` for long prompts in scripts.

### 2026-11-19 — Phase 4 complete (F5 attention on GPU, full GPU forward)
**Files**
| File | Owner | Purpose |
|---|---|---|
| `src/kernels/attention.{h,cu}` | Saad F5 | unfused causal attention, 4 kernels: `kv_append` (writes K/V into the cache, layout D3) → `attn_scores` (QKᵀ·scale, 1 thread/score, batched over heads via `blockIdx.z`, masked scores skipped) → `softmax_causal` (1 block/row, **block max + block sum reductions**, masked tail zeroed) → `attn_av` (P·V, warp over head_dim = coalesced V reads, writes merged heads) |
| `src/kernels/block_reduce.cuh` | shared (Shayan F4 / Saad F5) | `block_sum` / `block_max` shared-memory tree reductions (LayerNorm refactored to use it; warp-shuffle version = Phase 6) |
| `src/engine/gpu_model.{h,cu}` | Saad F6 | CPU attention stand-in **removed**; device KV cache `[L][H][n_ctx][hd]` (Small 75 MB … XL 629 MB) + score scratch `[H][n_ctx][n_ctx]` allocated once. Forward now works for any `pos0` (continuing a cached sequence) |
| `tests/test_kernels.cu` | Farhan F9 | + 7 attention cases (output + exact cache check) |

The attention kernels already take `pos0` + the cache, so the Phase-5 decode path (T = 1) uses the same code. The unit tests already cover decode at positions 0, 300 and 1023, and chunked prefill.

**Acceptance results**
- **Unit tests: 49/49 pass.** Attention vs CPU: max error ≤ 1.0e-6 (ratio ≤ 0.008) for prefill 253 / 1024 tokens, decode at pos 0 / 300 / 1023, chunk of 17 at pos 40; Small / Medium / XL head counts. K/V cache contents bit-exact.
- **Full GPU forward vs PyTorch, all 4 sizes × 5 prompts — ALL PASS:**

| Model | Tensors per prompt | Worst ratio (D7 rule) | Logits max abs err | Top-1 agreement |
|---|---|---|---|---|
| Small | 123/123 | 0.082 | ≤ 6.7e-4 | 100% |
| Medium | 243/243 | 0.113 | ≤ 8.9e-4 | 100% |
| Large | 363/363 | 0.029 | ≤ 9.2e-5 | 100% |
| XL | 483/483 | 0.220 | ≤ 6.9e-5 | 100% |

- The Phase-2 depth risk did **not** materialize: Large/XL are better-conditioned than Medium (their logits errors are ~10× smaller).
- Fixed: nvcc warning #221 — MSVC's `INFINITY` macro is an overflowing constant for nvcc → use `CUDART_INF_F` / `std::numeric_limits`.

Disk (measured): `verify/ref` 3.6 GB + `verify/out` 4.4 GB (CPU + GPU dumps), git-ignored, on D:. Safe to delete; regenerate with `verify/dump_reference.py` / `check_layers.py`.

**Git:** Phases 0–4 committed as `db1de00` on `main` (initial commit, 69 files; repo-local identity "Shayan Mustafa").

### 2026-11-19 — Phase 5 complete (F6 KV cache + generation, F7 GPU sampling, gpt2.exe CLI)
**Files**
| File | Owner | Purpose |
|---|---|---|
| `src/kernels/sampling.{h,cu}` | Shayan F7 | `argmax_kernel` (greedy) and `sample_kernel` (temperature + top-k) — single 1024-thread block over the vocabulary. **Exact radix select** (8 passes × 8 bits on 64-bit rank keys) for top-k; block max; per-thread contiguous chunks + **Hillis-Steele prefix scan** (double) for the inverse CDF in ascending id order (D11) |
| `src/engine/gpu_model.{h,cu}` | Saad F6 | `step()` = forward (prefill: GEMM path, decode: T=1 → GEMV path + attention over the cache) → GPU sampling → 4-byte copy of the token id (the only per-token device→host transfer) |
| `src/apps/cli_runner.h` | Saad F6 | shared CLI flow for `gpt2.exe` and `gpt2_cpu.exe` (D12) |
| `src/apps/gpt2_main.cpp` → `gpt2.exe` | Saad F6 | full GPU CLI: streaming UTF-8 text, stats, `--json`, `--dump` |
| `tests/test_sampling.cu` → `test_sampling.exe` | Farhan F9 | GPU sampler vs CPU sampler on identical logits |
| `verify/check_sampling.py` | Farhan F9 | sampled sequences GPU exe vs CPU exe with the same seed |

**Acceptance results**
- **Greedy GPU generation vs HF: 20/20 token-identical** (Small, Medium, Large, XL × 5 prompts × 64 tokens). Smallest top-2 logit gap seen: 1.36e-3 (Large/"facts") — still matched.
- **Sampler kernel vs CPU sampler on identical logits: 3,200/3,200 identical** (greedy, T ∈ {0.7, 0.8, 1, 1.5, 2}, top-k ∈ {1, 5, 40, 1000, V, full}, every 4th trial with massive exact ties).
- **End-to-end sampled sequences GPU vs CPU (Small, 64 tok):** top-k 40: **15/15 identical**. Full vocab: 8/15 identical; all 7 divergences are CDF-boundary flips to a neighbouring token id (|Δid| = 1–3) caused by ~1e-4 logit differences → documented as D10, not a bug.
- Context limit (Q21) on GPU: 1000-token prompt + 64 → 24 tokens + warning; 1-token prompt + 1023 new tokens fills the full 1024-token context.
- CPU regression after the CLI refactor: greedy still 5/5 identical to HF.

**First GPU performance numbers (all-naive kernels; 253-token prompt, 128 greedy tokens, warm, median decode step)**
| Model | Prefill | Decode | vs CPU serial (decode / prefill) |
|---|---|---|---|
| Small | 34.4 ms (7,344 tok/s) | 5.01 ms/tok (**199.8 tok/s**) | 7.3× / 33× |
| Medium | 112.2 ms (2,255 tok/s) | 12.10 ms/tok (**82.7 tok/s**) | 7.5× / 42× |
| Large | 251.1 ms (1,008 tok/s) | 21.94 ms/tok (**45.6 tok/s**) | — |
| XL | 495.9 ms (510 tok/s) | 36.39 ms/tok (**27.5 tok/s**) | — |

**Git:** Phase 5 committed as `baee05e`.

Decode for Small (5.0 ms/tok) vs the bandwidth ceiling: one decode step reads ≈ 0.52 GB (transformer weights 0.34 GB + transposed LM head 0.15 GB + KV cache ≈ 0.03 GB at ~380 positions; `wte`/`wpe` only one row each) → ≈ 1.7 ms/tok at the measured 302 GB/s. The naive engine therefore reaches **≈ 35% of achievable bandwidth**. This is the main target for Phase 6.

### 2026-11-19 — Phase 6 complete (Optimization I + OpenMP baseline)
Full numbers and analysis: **`docs/07-results-log.md` (Phase 6 section)**; raw data in `bench/results/`.

**Files**
| File | Owner | Purpose |
|---|---|---|
| `src/kernels/matmul.{h,cu}` | Saad F3 | + `matmul_tiled` (32×32 shared-memory tiles, PMPP), `matmul_tiled_reg` (64×64 block, 4×4 register tile/thread, conflict-free strided mapping), `gemv_splitk` (grid = column tiles × K slices, 8 warps, `float4` loads, fixed-order reduction → deterministic), cuBLAS `Sgemm`/`Sgemv` reference (row-major via the transpose identity, no TF32); dispatcher per implementation |
| `src/kernels/block_reduce.cuh` | Shayan F4 / Saad F5 | + warp-shuffle `block_sum_warp`/`block_max_warp`; tree versions kept; compile-time selection |
| `src/kernels/layernorm.{h,cu}` | Shayan F4 | + warp version: row cached in dynamic shared memory + shuffle reductions (`ReduceImpl` parameter) |
| `src/kernels/attention.{h,cu}` | Saad F5 | softmax templated on tree/warp reductions |
| `src/engine/gpu_model.{h,cu}` | Saad F6 | default `tiled_reg` (D13); `warmup()` (D14) |
| `src/cpu/cpu_ops.cpp` | Shayan F8 | task bodies in non-inlined helpers (D15), adaptive decode tiles, dynamic matmul schedule |
| CMake `gpt2_cpu_omp.exe` | Shayan F8 | same sources + `/openmp:llvm` |
| `bench/bench_kernels.cu` → `bench_kernels.exe` | all F10 | kernel micro-benchmarks (D16) |
| `bench/bench_common.py`, `bench/e2e_gpu.py`, `bench/omp_scaling.py` | all F10 / Shayan F8 | end-to-end GPU per implementation; OpenMP thread scaling |
| `docs/07-results-log.md` | all | measured results |

**Acceptance results**
- **Unit tests 124/124 pass:** GEMM naive/tiled/tiled_reg/cuBLAS × 9 shapes (incl. 65×67×129 just over tile sizes; outputs NaN-pre-filled to catch unwritten elements), GEMV naive/split-K/cuBLAS × 8 shapes (incl. K < 8 warps), LayerNorm and attention with both reduction variants.
- **End-to-end:** greedy vs HF token-identical for `tiled`, `tiled_reg`, `cublas` on Small (5 prompts each) and for the default `tiled_reg` on Medium, Large, XL (15/15). Layer-by-layer vs PyTorch (default): Small 5/5, Medium 5/5 (worst ratio 0.448).
- **CPU:** serial and OpenMP builds both greedy-identical to HF and pass all layers; the error ratios are identical across both builds (same per-element summation order).

**Headline numbers (Small, 253-token prompt)** — decode tok/s: CPU serial 32.6 → OpenMP 73.2 (6 thr) → GPU naive 205 → **GPU tiled_reg 319** (cuBLAS 333). Prefill tok/s: 240 → 1,890 (28 thr) → 7,893 → **14,276** (cuBLAS 29,625).
GPU decode gain vs Phase 5: +37 to +55% across sizes; XL decode now at 82% of measured DRAM bandwidth.

**Problems found + fixed during the phase**
1. Benchmark artifact: cache-hot GEMV "reached" 1.2 TB/s (weights fit in the 40 MB L2) → rotating ≥ 160 MB weight copies (D16).
2. Fresh-process first prefill included lazy kernel loading + cuBLAS init → `GpuModel::warmup()` (D14).
3. OpenMP build 4.8× slower than serial at 1 thread: MSVC doesn't vectorize inside outlined OpenMP regions → helper functions (D15), verified with `/Qvec-report:2`.
4. My NB=32 decode-tile change slowed serial decode by 40% (36.6 → 51.1 ms) → adaptive tiles; serial decode is now 30.6 ms (better than Phase 2).
5. A PowerShell text replace re-encoded two Python scripts (em-dash mojibake + BOM) → repaired with Python; use Python for scripted edits of UTF-8 files.

**Experiment (no change kept for decode):** `schedule(dynamic,1)` for matmul to balance P/E cores did not improve decode past 8 threads (19–20 ms either way) → decode is bandwidth + fork/join bound (~40 GB/s CPU ceiling), not imbalance-bound. Kept for its small prefill gain at 8 threads (5.6× → 6.3×).

**Open items carried to Phase 7:** naive attention QKᵀ/P·V kernels (≈ 25% of Small decode time, 4.7 ms for a 1024-token prefill), narrow-N GEMM occupancy (fc-proj / attn-proj at 19–26% of cuBLAS), ~170 kernel launches per decoded token.


### 2026-11-30 — Phase 7 complete (Profiling + Optimization II)
Numbers: `docs/07-results-log.md` Phase 7 (includes **corrections to Phase 6 statements that were estimates**).

**Files:** `src/common/gpu_profiler.h` (`--profile`), `src/kernels/attention_fused.cu` (online-softmax prefill + key-split decode),
`src/kernels/matmul.{h,cu}` (`tiled_regk`, fused epilogues), `src/engine/gpu_model.{h,cu}`, `bench/ablation.py`,
`verify/{compare,check_layers,check_generation}.py`, `tests/test_kernels.cu`.

**Acceptance**
- Unit tests 246/246 (fused attention: 11 cases; fused epilogues bit-identical to separate kernels). Sampler 3,200/3,200.
- Greedy vs HF: 20/20 identical (4 sizes × 5 prompts, default config).
- Layers vs PyTorch: fused default passes on all 4 sizes × 5 prompts; `--no-fuse` (every tensor) on Small and Medium. Not run: `--no-fuse` on Large/XL.
- Nsight Systems + `--profile` breakdowns done. Nsight Compute reports done for Small (default + Phase 6 config, `bench/ncu_report.py`); XL not collected (memory), with unreliable rows flagged after cross-checking against Nsight Systems.

**Incidents:** (1) driver changed 571.59 → 596.71, baseline re-measured; (2) XL ran out of commit memory while a WSL VM held 9.7 GB →
check script frees the HF model first, unused score buffer no longer allocated; (3) the PC rebooted mid-check, checks rerun;
(4) I overwrote `bench/results/e2e_gpu.csv` with a small-only run and restored it from the git index.

**Git:** Phase 6 = `b4639d4`, Phase 7 + FP16 + Phase 8 scripts = `3e7292e`. Commit IDs changed on 2026-11-30 when the author email was replaced by the GitHub noreply address before the first push (trees identical). Remote: private GitHub repo `gpt2-cuda`.


### 2026-12-01 — Phase 8 in progress
- Done: `bench/run_benchmarks.py` (matrix, token check vs PyTorch, P-core pinning, interference guard), `bench/pytorch_baseline.py`, `bench/plots.py` (6 figures).
- The 2026-11-30 run stopped at 93 of 102 rows when the session ended (missing: Medium CPU) and is **preliminary, not for the report**: 44 rows have
  p90 > 1.10 x median, and our own GPU-bound decode varied ~20% between prompt lengths, so something else was using the GPU.
- Preliminary picture, to be confirmed: we generate faster than PyTorch at every size (gap shrinks with size); PyTorch processes long prompts faster
  than our engine, much faster with FP16.
- Pinning matters: PyTorch Small decode is 5.3 ms on P-cores, 11.7 ms on E-cores; ours is 2.07-2.11 ms on either.
- To do: full rerun on a quiet PC (needs ~12 GB free commit for XL), then figures, bandwidth analysis and results log section.

### 2026-12-01 — Phase 8 complete
- Full rerun on a quiet PC (Docker/WSL stopped with the user's permission): 102/102 rows, results and figures in `07-results-log.md` (Phase 8) and `bench/results/`.
- `docs/08-learn-the-project.{md,pdf}`: course for the team; `tools/md_to_pdf.py` regenerates the PDF.
- Not committed or pushed yet.

### 2026-12-01 — README, two usability fixes, Phase 9 report written
- `README.md`: how to run, options, setup, tests, problems. Every run command in it was executed in a fresh PowerShell except the fresh-clone setup (section 2).
- Fixed: `--prompt-file` fed a UTF-8 byte-order mark and the final line break to the model (`tests/test_prompt_file.py`); `env.ps1` left
  `ErrorActionPreference = Stop` in the user's shell.
- `report/main.tex` + `report/make_tables.py`. Structure checked by script (environments, references, files); **not compiled**: no LaTeX compiler is installed.

### 2026-12-01 — Phase 9 done: report compiled
- The user installed MiKTeX; `report/main.pdf` compiles with no errors, undefined references or overfull lines. Every page was checked visually.
- Review against the CSVs corrected two claims that were too favourable to us: PyTorch prefill is ahead at *every* length on Medium/Large/XL
  (not only long prompts), and our generation lead is at *equal precision* (PyTorch FP16 is 4-20% faster than our FP32 on XL).
- Also removed an unmeasured claim that the PyTorch loop is faster than `generate()`.
- Not tested: the fresh-clone setup in README section 2.

### 2026-12-01 — Ubuntu instructions, university name
- University (FAST NUCES Karachi) added to the report and README.
- README section 3: Ubuntu setup. Small portability fix so it can build with GCC: `cpu_ops.cpp` (noinline), `weights.cpp` (fseeko), OpenMP/AVX2 flags in
  `CMakeLists.txt`. **Not tested on Ubuntu** (the user asked for instructions only, nothing installed). Checked with MSYS2 GCC 16.2 on Windows: tokenizer test
  PASS, serial and OpenMP CPU programs build and run. Windows after the change: 294/294 kernel tests, tokenizer PASS, greedy check PASS (GPU and OpenMP CPU, Small).

### 2026-12-01 — Google Colab guide and notebook
- `docs/09-google-colab.md`, `notebooks/gpt2_colab.ipynb`. **Not run on Colab.** All code cells were run on this PC in a clean folder from a ZIP of commit
  `1e15ad1` (fake Colab upload; token path not exercised): download, export, build, generation, 294 kernel tests, 3,200 sampler draws, tokenizer, greedy check: all PASS.
  This also exercises the setup steps of README section 2 from a clean copy, except creating the virtual environment and `build.ps1`.
- T4 target (`sm_75`) and the CUDA 13 template rule (`-static-global-template-stub=true`): both build; 294/294 kernel tests PASS (run on the RTX 4000 Ada).
