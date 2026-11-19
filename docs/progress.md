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
| 5 | F6 KV cache + generation, F7 sampling, CLI | ⬜ | |
| 6 | Optimization I + OpenMP | ⬜ | |
| 7 | Profiling + Optimization II | ⬜ | |
| 8 | Benchmarks & scaling | ⬜ | |
| 9 | Report & demo | ⬜ | |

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
