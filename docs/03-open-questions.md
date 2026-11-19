# 03 — Ambiguities & Open Questions

Each item gives: what the proposal says → why it's unclear → the question → **proposed default**.
Answer by ID (e.g. "Q9: FP32 only"). Writing "defaults OK" accepts every default you don't override.
Once answered, the answers go into `04-decisions.md`.

Legend: 🔴 blocks planning · 🟠 affects architecture · 🟢 detail with a safe default

**STATUS 2026-11-17: all questions answered or defaulted. See `04-decisions.md` for final answers.**
Changed from the defaults below: Q5 → native Windows CUDA (not WSL2); Q14 → tokenizer fully in C++; Q2 → no deadline tracking.
Still open: Q7 (performance-counter access).
This file is kept as the historical record of the ambiguities.

---

## A. Highlighted ambiguities / inconsistencies in the proposal

| # | Proposal text | Problem |
|---|---|---|
| A1 | "Hardware: NVIDIA RTX 4000 (20 GB)" | "RTX 4000" could mean the 2018 Quadro RTX 4000 (8 GB) or the RTX 4000 **Ada** (20 GB). **Resolved:** this machine has the RTX 4000 Ada, CC 8.9. The report should use the full name. |
| A2 | F2 "tokenization using `tiktoken`" + "engine … takes a text prompt and generates text" | `tiktoken` is a Python library, but the engine is C++. The proposal doesn't say how text gets into and out of the C++ binary. → **Q14** |
| A3 | Tools: Python "used **only** for weight export, tokenization and correctness checks" | F10 also needs **PyTorch performance baselines**, which run in Python. Small wording gap; the report should list benchmarking too. |
| A4 | "Dimensions are read from a config file" | Doesn't say whether this is a separate file (JSON/INI) or a header inside the weight binary. JSON needs a parser in C++. → **Q12** |
| A5 | F3 "naive, then tiled shared-memory matmul" | Batch=1 **decode** is matrix×vector (M=1). A tiled GEMM kernel gives almost no benefit there because decode is bandwidth-bound. Decode performance depends on a good **GEMV** kernel, which the proposal doesn't mention. → **Q16** |
| A6 | F3 "cuBLAS used only as a performance reference" | Unclear whether cuBLAS is only in a matmul micro-benchmark or also a runtime switch for the full model (to compare our full model against a cuBLAS-backed one). → **Q15** |
| A7 | Week-3 milestone: "matching PyTorch outputs"; F9 | "Matching" has no tolerance defined. GPU FP32 sums in a different order than PyTorch, so exact equality is impossible. → **Q10** |
| A8 | F5 "softmax using parallel reduction" | Unclear whether attention is unfused (QKᵀ → softmax → ·V) or a fused, FlashAttention-style kernel. LayerNorm also needs reductions; Week 6's "optimized reductions" doesn't say which kernels. → **Q17** |
| A9 | F4 lists bias add, residual add, GELU as **separate** kernels | Unclear whether kernel fusion (e.g. bias+GELU, residual+LayerNorm, bias into matmul epilogue) is allowed later as an optimization. → **Q18** |
| A10 | F8 "full forward pass" (CPU) | A single forward pass vs full **generation with KV cache**? Without a KV cache on the CPU, the tok/s speedup would be unfairly inflated. → **Q23** |
| A11 | F10 "comparison with PyTorch" | PyTorch config not specified: eager vs `torch.compile`, FP32 vs FP16, HF `generate` with/without KV cache. Results vary a lot depending on this. → **Q25** |
| A12 | F10 "scaling across GPT-2 sizes" | Unclear whether CPU baselines also run on Large/XL. Serial CPU on XL (~6 GB of weights read per token) will be very slow. → **Q26** |
| A13 | Precision never mentioned | FP32 is implied by the pretrained weights, but FP16/BF16/Tensor Cores are neither included nor excluded. → **Q9** |
| A14 | Batch size never mentioned | Assumed batch = 1 (single prompt). → **Q20** |
| A15 | Context = 1024 | Behaviour when prompt + generated tokens exceed 1024 isn't defined. → **Q21** |
| A16 | F7 sampling "on GPU" | RNG source (cuRAND or our own) and reproducibility/seed not specified. Top-k on GPU needs a selection algorithm, which isn't specified either. → **Q22** |
| A17 | Week 2 "CPU serial **reference**" | The serial CPU code is both a **baseline** (F8) and a **reference** for debugging GPU kernels. Good idea, but it creates a dependency: Shayan's F8 must be done in Week 2 before Shayan's F4 in Week 3. |
| A18 | Week 4 "full forward pass verified" | Requires F9 (Farhan), F3 (Saad), F4 (Shayan) and F5 (Saad) all done and integrated, so agreed interfaces are needed by Week 2. Integration risk. |
| A19 | F10 "achieved memory bandwidth vs GPU peak" | Unclear whether this is computed analytically (bytes ÷ time) or measured with Nsight Compute. Nsight Compute needs counter permissions, which need admin. → **Q7, Q28** |
| A20 | Nsight Systems/Compute listed as tools | **Not installed**, and the user isn't an admin (see 02-environment.md). → **Q5, Q7** |

---

## B. Questions

### Scope & team
- **Q1 🔴 What am I implementing?** All of F1–F10, or only Shayan's items (F4, F7, F8)? Or all of it, with teammates reviewing?
  *Default:* the whole engine in one repo, organized by owner so each member can explain and present their part.
- **Q2 🔴 Deadline.** Today is 2026-11-17. Which week of the 9-week timeline are we in, and what is the final submission/demo date? Is the end-of-Week-3 milestone formally evaluated?
  *Default:* Week 1 starts now; final ≈ 2027-01-19.
- **Q3 🟠 Code-reuse policy.** The proposal cites Karpathy's `llm.c`. May we adapt code from it, or must every kernel be written independently?
  *Default:* use `llm.c` only as a design reference (file format ideas, structure); write all kernels ourselves and cite it.
- **Q4 🟢 Version control.** Should I `git init`, and is there a shared GitHub repo for the team?
  *Default:* `git init` locally now; add a remote when you give me one.

### Environment
- **Q5 🔴 Toolchain route.** No `nvcc`, no admin rights. Options:
  (a) ask the lab admin to install CUDA 12.8 + Nsight Systems/Compute on Windows (+ VS 2022 Build Tools);
  (b) use WSL2 Ubuntu (you know the sudo password): install CUDA 12.8 for WSL + gcc-14;
  (c) pip-installed `nvidia-cuda-nvcc-cu12` on Windows with VS 2026 (no admin needed, but unsupported and fragile).
  *Default:* (b) WSL2 now; (a) in parallel for Nsight on Windows.
- **Q6 🟠 Teammates' machines.** Do Saad and Farhan build on the same kind of lab machine (Windows, RTX 4000 Ada)? Must the build work on both Windows and Linux?
  *Default:* CMake project that builds on Linux/WSL (primary) and Windows/MSVC.
- **Q7 🟠 Profiler permissions.** Can the lab admin enable "Allow access to GPU performance counters to all users" in the NVIDIA Control Panel? Without it, Nsight Compute can't collect per-kernel hardware metrics.
  *Default:* request it; meanwhile use CUDA events + analytic bandwidth.
- **Q8 🟢 Storage.** Put weights, HF cache and results on `D:` (C: has ~11 GB free)?
  *Default:* yes, e.g. `D:\gpt2_models`.

### Numerics & correctness
- **Q9 🟠 Precision.** FP32 everywhere? Are FP16/BF16 or Tensor Cores (WMMA) in scope, even as a stretch goal?
  *Default:* FP32 for everything required; FP16 weights/KV as an optional Week 7 stretch.
- **Q10 🟠 Definition of "matches PyTorch".**
  *Default:* per-layer activations max-abs-error ≤ 1e-4 (relative ≤ 1e-3), final logits max-abs-error ≤ 1e-3, **and** greedy decoding produces exactly the same first 50 tokens as HF for 5 fixed prompts.
- **Q11 🟢 GELU variant.** GPT-2 uses the tanh approximation (`gelu_new`). Match it exactly?
  *Default:* yes.

### Weights, config, tokenizer
- **Q12 🟠 Config file format.**
  *Default:* the weight binary starts with a fixed header (magic, version, n_layer, n_head, d_model, n_ctx, vocab, dtype), so C++ needs no JSON parser. Also write a readable `config.txt` next to it for humans.
- **Q13 🟢 One file per model size?**
  *Default:* yes: `gpt2-small.bin`, `gpt2-medium.bin`, …
- **Q14 🔴 How text gets in and out of the C++ engine** (A2). Options:
  (a) Python driver: tiktoken encodes → passes IDs to the C++ binary → C++ returns IDs → Python decodes;
  (b) Python encodes the prompt; the exporter also dumps the 50,257 token byte-strings to a file, so **C++ decodes and streams text itself** (llm.c approach);
  (c) full BPE encoder + decoder in C++ (tiktoken used only to verify).
  *Default:* (b).

### Kernels & engine design
- **Q15 🟢 cuBLAS role.** *Default:* a runtime flag `--matmul=naive|tiled|cublas` so we can do both micro-benchmarks and end-to-end comparisons; reported clearly as the reference, not our engine.
- **Q16 🟠 Dedicated GEMV kernel for decode** (A5), counted under F3? *Default:* yes.
- **Q17 🟠 Attention structure.** *Default:* unfused first (QKᵀ, masked softmax via block reduction, ·V); a fused kernel (online softmax) as a Week 6–7 optimization, keeping both for comparison.
- **Q18 🟢 Kernel fusion allowed as an optimization?** *Default:* yes; keep the unfused versions so each fusion's gain can be measured.
- **Q19 🟢 CUDA Graphs / streams for the decode loop?** *Default:* stretch goal (cuts kernel-launch overhead, which matters for Small).
- **Q20 🟢 Batch size.** *Default:* 1 only.
- **Q21 🟢 Context overflow.** *Default:* reject or stop when prompt + max_new_tokens > n_ctx (1024); no sliding window.

### Sampling
- **Q22 🟢 RNG + top-k.** *Default:* our own counter-based RNG (deterministic for a given `--seed`, so CPU and GPU sample identically); top-k via block-level selection; temperature applied before softmax; defaults k=40, T=1.0. Top-p not included.

### Baselines
- **Q23 🟠 CPU baseline scope** (A10). *Default:* full generation with KV cache (prefill + decode), same code structure as GPU, so the tok/s comparison is fair.
- **Q24 🟢 CPU optimization level.** *Default:* `-O3 -march=native` with compiler auto-vectorization; no hand-written AVX intrinsics. OpenMP parallelizes matmul rows, attention heads and element-wise loops. Report thread scaling 1→28.
- **Q25 🟠 PyTorch comparison config** (A11). *Default:* HF `transformers` FP32 eager on the same GPU, `use_cache=True`, greedy, same prompt/length. Optionally also FP16 and `torch.compile`, reported as "for context".
- **Q26 🟢 CPU baselines across sizes.** *Default:* CPU serial + OpenMP on Small and Medium; GPU + PyTorch on all four sizes.

### Evaluation & deliverables
- **Q27 🟢 Benchmark protocol.** *Default:* prompt lengths {16, 128, 512}, generate 128 tokens, 3 warm-up + 10 timed runs, report median and p90; timing via CUDA events.
- **Q28 🟢 Bandwidth measurement.** *Default:* analytic (bytes of weights + KV read per token ÷ time) plus Nsight Compute DRAM throughput if counters are available. Compare against a measured `cudaMemcpy` device-to-device peak, not just the spec sheet.
- **Q29 🟢 Demo format.** *Default:* CLI, e.g. `gpt2 --model small --prompt "..." --max-new 100 --temperature 0.8 --top-k 40`, streaming text as it's generated and printing tok/s at the end.
- **Q30 🟢 Report.** LaTeX (like the proposal)? Should I help draft it in Week 9? *Default:* yes, LaTeX.
