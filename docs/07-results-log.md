# 07 — Results Log (measured performance)

All numbers are measured on this PC: RTX 4000 Ada (sm_89, 302 GB/s measured / 360 GB/s theoretical DRAM bandwidth,
26.7 TFLOPS FP32 peak) and an i7-14700 (8P + 12E cores, 28 threads). FP32 everywhere. Raw data is in `bench/results/`.
Re-run: `bench_kernels.exe`, `python bench/e2e_gpu.py`, `python bench/omp_scaling.py --model small|medium`.

---

## Phase 6 — Optimization I + OpenMP (2026-11-19)

### 6.1 Kernel micro-benchmarks (`bench_kernels.exe` → `bench/results/kernels_phase6.md`)
Method: CUDA events around batches of 20 back-to-back launches, median of 15 batches. The weight operand rotates
over ≥ 160 MB of copies so every launch reads it from DRAM, as in real inference (the 40 MB L2 would otherwise
hold a single 2–41 MB weight matrix — the first, cache-hot measurement showed an impossible 1.2 TB/s).

**GEMM (prefill), GFLOP/s**
| Shape (M×K×N) | naive | tiled 32×32 | tiled_reg 64×64 / 4×4 | cuBLAS | tiled_reg vs naive | tiled_reg as % of cuBLAS |
|---|---|---|---|---|---|---|
| Small qkv 256×768×2304 | 1,630 | 2,095 | 4,635 | 13,033 | 2.8× | 36% |
| Small attn-proj 256×768×768 | 1,654 | 2,013 | 2,460 | 9,578 | 1.5× | 26% |
| Small fc 256×768×3072 | 1,709 | 2,095 | 4,870 | 13,749 | 2.8× | 35% |
| Small fc-proj 256×3072×768 | 1,665 | 2,072 | 2,503 | 12,990 | 1.5× | 19% |
| Small fc 1024×768×3072 | 1,727 | 2,133 | 5,563 | 12,529 | 3.2× | 44% |
| XL fc 256×1600×6400 | 1,695 | 1,935 | 4,932 | 11,200 | 2.9× | 44% |
| Small LM head 256×768×50257 | 1,094 | 1,834 | 5,020 | 11,723 | 4.6× | 43% |

- Tiling alone (32×32 shared memory) gives only 1.2–1.7×: the inner loop still does 1 FMA per 2 shared-memory loads.
- Register tiling (4×4 outputs per thread → 16 FMAs per 8 shared loads) gives 1.5–4.6× over naive (up to 21% of FP32 peak).
- Weak shapes are the narrow-N ones (N = 768): a 64×64 block grid has only 4×12 = 48 blocks = 1 per SM → low occupancy. Candidate fix (Phase 7): split-K or smaller tiles for narrow outputs.
- cuBLAS stays 2.2–5× ahead (larger tiles, double buffering, vectorized loads, tuned per shape) — reported as reference only (Q15).

**GEMV (decode, M = 1), effective bandwidth (weights read once, L2-cold)**
| Shape (K×N) | weights | naive | split-K | cuBLAS | split-K vs naive |
|---|---|---|---|---|---|
| Small qkv 768×2304 | 7.1 MB | 180 GB/s | 264 GB/s | 290 GB/s | 1.5× |
| Small attn-proj 768×768 | 2.4 MB | 66 GB/s | 171 GB/s | 206 GB/s | 2.6× |
| Small fc 768×3072 | 9.4 MB | 225 GB/s | 279 GB/s | 291 GB/s | 1.2× |
| Small fc-proj 3072×768 | 9.4 MB | 70 GB/s | 272 GB/s | 296 GB/s | 3.9× |
| Small LM head 768×50257 | 154 MB | 326 GB/s | 325 GB/s | 326 GB/s | 1.0× |
| XL fc 1600×6400 | 41 MB | 309 GB/s | 316 GB/s | 307 GB/s | 1.0× |
| XL fc-proj 6400×1600 | 41 MB | 142 GB/s | 314 GB/s | 320 GB/s | 2.2× |
| XL LM head 1600×50257 | 322 MB | 322 GB/s | 324 GB/s | 328 GB/s | 1.0× |

- The naive GEMV is only weak when **N is small**: it launches N threads, e.g. 3 blocks for N = 768 on a 48-SM GPU. Split-K multiplies the block count by slicing K, reaching ~270–325 GB/s (= DRAM speed; slightly above `bandwidthTest`'s 302 GB/s copy figure because a GEMV only reads). It's on par with cuBLAS.
- Wide outputs (LM head, N = 50,257) were already bandwidth-bound with the naive kernel.

**Reductions: shared-memory tree vs warp shuffle**
| Kernel | Case | tree | warp | speedup |
|---|---|---|---|---|
| LayerNorm | 1×768 | 6.0 µs | 5.5 µs | 1.10× |
| LayerNorm | 1024×768 | 15.2 µs | 12.0 µs | 1.26× |
| LayerNorm | 1024×1600 | 19.3 µs | 14.9 µs | 1.30× |
| Attention (4 kernels) | prefill T=256, Small | 337 µs | 325 µs | 1.04× |
| Attention (4 kernels) | decode at pos 512, Small | 65.4 µs | 64.5 µs | 1.01× |

- LayerNorm gains 10–30% (warp shuffles + reading the row once into shared memory). For attention the softmax is a small part: the time is in the naive **QKᵀ and P·V kernels** (65 µs per layer per decoded token, 4.7 ms for a 1024-token prefill) → main Phase-7 target (fused attention).

### 6.2 End-to-end GPU engine (`bench/e2e_gpu.py` → `bench/results/e2e_gpu.csv`)
253-token prompt, 128 greedy tokens, median decode step, warm process (kernels/cuBLAS pre-loaded by `GpuModel::warmup()`).
Decode BW = bytes a decode step must read (weights + transposed LM head + KV cache) ÷ step time.

| Model | --matmul | Prefill ms | Prefill tok/s | Decode ms/tok | Decode tok/s | Decode BW (% of 302 GB/s) |
|---|---|---|---|---|---|---|
| Small | naive | 32.1 | 7,893 | 4.88 | 204.9 | 106 GB/s (35%) |
| Small | tiled | 26.2 | 9,669 | 3.15 | 317.5 | 164 GB/s (54%) |
| Small | **tiled_reg** | 17.7 | 14,276 | 3.14 | **318.5** | 165 GB/s (55%) |
| Small | cuBLAS | 8.5 | 29,625 | 3.00 | 333.1 | 173 GB/s (57%) |
| Medium | naive | 104.6 | 2,419 | 11.67 | 85.7 | 127 GB/s (42%) |
| Medium | tiled | 90.7 | 2,790 | 7.56 | 132.3 | 196 GB/s (65%) |
| Medium | **tiled_reg** | 54.4 | 4,650 | 7.57 | **132.1** | 195 GB/s (65%) |
| Medium | cuBLAS | 24.6 | 10,296 | 7.31 | 136.8 | 202 GB/s (67%) |
| Large | naive | 236.4 | 1,070 | 21.24 | 47.1 | 151 GB/s (50%) |
| Large | tiled | 199.8 | 1,266 | 14.35 | 69.7 | 224 GB/s (74%) |
| Large | **tiled_reg** | 107.0 | 2,365 | 14.37 | **69.6** | 223 GB/s (74%) |
| Large | cuBLAS | 51.5 | 4,915 | 14.03 | 71.3 | 229 GB/s (76%) |
| XL | naive | 484.3 | 522 | 35.68 | 28.0 | 180 GB/s (60%) |
| XL | tiled | 425.9 | 594 | 25.87 | 38.7 | 248 GB/s (82%) |
| XL | **tiled_reg** | 225.2 | 1,124 | 25.97 | **38.5** | 247 GB/s (82%) |
| XL | cuBLAS | 105.6 | 2,396 | 25.64 | 39.0 | 250 GB/s (83%) |

Phase-6 gains of the default (`tiled_reg`) over the Phase-5 naive engine: **decode +37 to +55%** (Small 205 → 319 tok/s,
XL 28.0 → 38.5 tok/s); **prefill 1.8–2.2× faster**. Decode is within 2–5% of the cuBLAS reference; prefill is 2.1–2.6× behind cuBLAS.

**Why Small decode only reaches 55% of bandwidth:** per token, Small launches ~170 small kernels (12 layers × ~14 + LM
head + sampling). At ~3 ms/token, the naive attention kernels (~0.75 ms at ~380 positions) and launch/idle gaps between
tiny kernels make up much of the remaining time. Larger models amortize this better (XL: 82%) → Phase 7 targets
(fused attention, kernel fusion, CUDA Graphs).

**Measurement fix found here:** without warm-up, the first prefill of a fresh process included CUDA's lazy kernel loading
and cuBLAS initialization (cuBLAS Small prefill measured 52.9 ms instead of 8.5 ms) → `GpuModel::warmup()` runs both code
paths once at construction.

### 6.3 OpenMP CPU baseline (`bench/omp_scaling.py` → `bench/results/omp_scaling_small.csv`)
GPT-2 Small, 253-token prompt, 32 greedy tokens, best of 3; `gpt2_cpu_omp.exe` = same source as `gpt2_cpu.exe` + `/openmp:llvm`.

| Threads | Prefill ms | Prefill tok/s | Decode ms/tok | Decode tok/s | Prefill speedup | Decode speedup | Decode efficiency |
|---|---|---|---|---|---|---|---|
| serial exe | 1,056 | 240 | 30.69 | 32.6 | 1.00× | 1.00× | — |
| 1 | 1,044 | 242 | 31.82 | 31.4 | 1.01× | 0.96× | 96% |
| 2 | 503 | 502 | 18.27 | 54.7 | 2.10× | 1.68× | 84% |
| 4 | 272 | 931 | 15.33 | 65.2 | 3.89× | 2.00× | 50% |
| 6 | 201 | 1,259 | 13.67 | **73.2** | 5.25× | **2.25×** | 37% |
| 8 | 167 | 1,511 | 14.17 | 70.6 | 6.31× | 2.17× | 27% |
| 12 | 171 | 1,478 | 18.81 | 53.2 | 6.17× | 1.63× | 14% |
| 16 | 165 | 1,535 | 19.65 | 50.9 | 6.41× | 1.56× | 10% |
| 20 | 148 | 1,711 | 19.80 | 50.5 | 7.14× | 1.55× | 8% |
| 24 | 143 | 1,763 | 19.37 | 51.6 | 7.36× | 1.58× | 7% |
| 28 | 134 | **1,890** | 20.23 | 49.4 | **7.89×** | 1.52× | 5% |

- **Prefill (compute-bound) scales to 7.9× at 28 threads**; near-linear up to 4 threads, then the hybrid CPU shows: 8 P-cores first, then E-cores and hyper-threads add less.
- **Decode (memory-bound) peaks at 6 threads (2.25×)** and gets slower past 8. At the peak it streams ≈ 0.52 GB/token in 13.7 ms ≈ 38 GB/s. More threads cannot add bandwidth. Each token also needs ~100 parallel-region fork/joins (≈ 8 per layer), whose cost grows with the thread count. A dynamic schedule (to let P-cores take more tiles) did **not** change this (tested, see progress log).
**GPT-2 Medium** (`bench/results/omp_scaling_medium.csv`, best of 2)
| Threads | Prefill ms | Prefill tok/s | Decode ms/tok | Decode tok/s | Prefill speedup | Decode speedup |
|---|---|---|---|---|---|---|
| serial exe | 3,891 | 65 | 74.96 | 13.3 | 1.00× | 1.00× |
| 1 | 3,709 | 68 | 76.09 | 13.1 | 1.05× | 0.99× |
| 2 | 1,834 | 138 | 49.67 | 20.1 | 2.12× | 1.51× |
| 4 | 982 | 258 | 40.86 | 24.5 | 3.96× | 1.83× |
| 6 | 690 | 366 | 38.27 | 26.1 | 5.64× | 1.96× |
| 8 | 589 | 429 | 34.89 | **28.7** | 6.60× | **2.15×** |
| 12 | 618 | 409 | 49.08 | 20.4 | 6.29× | 1.53× |
| 16 | 630 | 402 | 55.67 | 18.0 | 6.17× | 1.35× |
| 20 | 592 | 427 | 56.37 | 17.7 | 6.57× | 1.33× |
| 24 | 535 | 473 | 55.34 | 18.1 | 7.28× | 1.35× |
| 28 | 486 | **521** | 50.95 | 19.6 | **8.01×** | 1.47× |

Both sizes agree: the CPU decode ceiling is **≈ 40 GB/s** of memory bandwidth (Small ≈ 38 GB/s at 6 threads,
Medium ≈ 1.42 GB/token ÷ 34.9 ms ≈ 41 GB/s at 8 threads). The GPU streams 7.5× more (302 GB/s), which is the
fundamental reason for the GPU's decode advantage.

- **Bug found + fixed (codegen):** the first OpenMP build was 4.8× slower than the serial build at 1 thread. MSVC's vectorizer rejects loops inside outlined OpenMP regions (C5002 reason 501). Moving each task body into a non-inlined helper restored identical vectorization (6 vectorized loops in both builds; verified with `/Qvec-report:2`). Serial decode also improved 36.6 → 30.6 ms/tok.

### 6.4 Headline comparison so far (GPT-2 Small, 253-token prompt)
| Backend | Prefill tok/s | Decode tok/s | Decode speedup vs CPU serial |
|---|---|---|---|
| CPU serial | 240 | 32.6 | 1.0× |
| CPU OpenMP (best: 28 thr prefill / 6 thr decode) | 1,890 | 73.2 | 2.2× |
| GPU naive (Phase 5) | 7,893 | 204.9 | 6.3× |
| GPU tiled_reg (default) | 14,276 | 318.5 | **9.8×** (4.4× vs best OpenMP) |
| GPU cuBLAS (reference) | 29,625 | 333.1 | 10.2× |
