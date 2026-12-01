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

> **CORRECTED in Phase 7 (see 7.4):** the next paragraph was an estimate, not a measurement. Measured: 256 kernels per token, gaps ~6%, and the attention cost is almost all P@V.

**Why Small decode only reaches 55% of bandwidth (superseded):** per token, Small launches ~170 small kernels (12 layers × ~14 + LM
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

> **CORRECTED in Phase 7 (see 7.4):** 40 GB/s is NOT the memory ceiling of this CPU (measured read bandwidth saturates at ~60 GB/s); the slowdown past 8 threads matches fork/join cost.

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

---

## Phase 7 — Profiling + Optimization II (2026-11-30)

**Driver changed between Phase 6 and Phase 7: 571.59 → 596.71** (outside our control). All Phase 7 comparisons therefore use
a Phase 6 configuration **re-measured in the same session**, with variants interleaved. Do not compare Phase 7 numbers with the
Phase 6 tables directly. bandwidthTest device-to-device on the new driver: 291 GB/s (was 302).

### 7.1 Ablation, 253-token prompt (`bench/ablation.py` → `bench/results/ablation_phase7.csv`, median of 5)
| Model | Variant | Prefill ms (min..max) | Decode ms/tok (min..max) | Decode tok/s | vs Phase 6 |
|---|---|---|---|---|---|
| small | Phase 6 (unfused) | 19.68 (19.42..25.98) | 3.237 (3.231..3.381) | 308.9 | 1.00x |
| small | + fused attention | 16.76 (16.55..17.18) | 2.299 (2.292..2.322) | 434.9 | 1.41x |
| small | + fused epilogues | 13.51 (13.49..14.50) | 2.139 (2.125..2.147) | 467.6 | 1.51x |
| small | + K-sliced GEMM (default) | 9.68 (9.41..10.22) | 2.132 (2.112..2.163) | 469.1 | 1.52x |
| small | cuBLAS, unfused attention | 9.07 (8.71..9.43) | 3.101 (3.070..3.147) | 322.4 | 1.04x |
| small | cuBLAS + our fused attention | 5.76 (5.69..6.23) | 2.190 (2.183..2.196) | 456.6 | 1.48x |
| medium | Phase 6 (unfused) | 58.77 (57.11..60.94) | 7.946 (7.831..8.246) | 125.9 | 1.00x |
| medium | + fused attention | 49.21 (48.82..49.71) | 6.112 (6.071..6.222) | 163.6 | 1.30x |
| medium | + fused epilogues | 46.29 (46.11..48.07) | 5.810 (5.711..6.031) | 172.1 | 1.37x |
| medium | + K-sliced GEMM (default) | 28.30 (28.02..29.50) | 5.725 (5.718..6.024) | 174.7 | 1.39x |
| medium | cuBLAS, unfused attention | 25.24 (25.15..33.11) | 7.604 (7.513..7.712) | 131.5 | 1.04x |
| medium | cuBLAS + our fused attention | 17.45 (17.22..17.56) | 5.827 (5.803..5.908) | 171.6 | 1.36x |
| large | Phase 6 (unfused) | 115.41 (112.98..116.91) | 14.897 (14.775..15.370) | 67.1 | 1.00x |
| large | + fused attention | 101.88 (98.83..106.54) | 12.444 (12.170..12.841) | 80.4 | 1.20x |
| large | + fused epilogues | 90.79 (89.12..94.36) | 11.790 (11.623..12.021) | 84.8 | 1.26x |
| large | + K-sliced GEMM (default) | 58.60 (58.19..59.04) | 11.758 (11.626..12.076) | 85.0 | 1.27x |
| large | cuBLAS, unfused attention | 54.87 (53.50..54.95) | 14.509 (14.374..14.945) | 68.9 | 1.03x |
| large | cuBLAS + our fused attention | 37.64 (37.28..40.06) | 11.953 (11.781..12.337) | 83.7 | 1.25x |
| xl | Phase 6 (unfused) | 230.95 (230.07..235.40) | 26.926 (26.671..27.011) | 37.1 | 1.00x |
| xl | + fused attention | 205.11 (204.40..205.47) | 23.337 (23.244..23.492) | 42.8 | 1.15x |
| xl | + fused epilogues | 198.78 (197.98..213.42) | 22.585 (22.555..23.196) | 44.3 | 1.19x |
| xl | + K-sliced GEMM (default) | 127.36 (127.26..128.20) | 22.583 (22.532..22.610) | 44.3 | 1.19x |
| xl | cuBLAS, unfused attention | 108.93 (107.48..117.41) | 26.421 (26.372..27.891) | 37.8 | 1.02x |
| xl | cuBLAS + our fused attention | 83.33 (82.51..84.37) | 22.972 (22.947..23.056) | 43.5 | 1.17x |

### 7.2 Ablation, 896-token prompt (`ablation_phase7_p896.csv`, median of 3)
| Model | Variant | Prefill ms (min..max) | Decode ms/tok (min..max) | Decode tok/s | vs Phase 6 |
|---|---|---|---|---|---|
| small | Phase 6 (unfused) | 81.33 (79.61..82.99) | 5.194 (5.131..5.245) | 192.5 | 1.00x |
| small | + fused attention | 44.31 (42.58..44.86) | 2.442 (2.434..2.453) | 409.5 | 2.13x |
| small | + fused epilogues | 40.85 (40.59..40.98) | 2.291 (2.268..2.291) | 436.5 | 2.27x |
| small | + K-sliced GEMM (default) | 29.93 (29.78..29.98) | 2.267 (2.260..2.278) | 441.2 | 2.29x |
| small | cuBLAS, unfused attention | 61.00 (60.08..61.89) | 4.999 (4.986..5.215) | 200.0 | 1.04x |
| small | cuBLAS + our fused attention | 23.09 (22.83..23.28) | 2.338 (2.330..2.339) | 427.7 | 2.22x |
| xl | Phase 6 (unfused) | 914.20 (912.43..920.14) | 34.568 (34.474..34.843) | 28.9 | 1.00x |
| xl | + fused attention | 614.21 (592.36..625.98) | 24.657 (23.707..24.733) | 40.6 | 1.40x |
| xl | + fused epilogues | 597.00 (581.70..598.83) | 23.853 (22.969..24.005) | 41.9 | 1.45x |
| xl | + K-sliced GEMM (default) | 393.23 (384.03..396.19) | 23.882 (22.971..23.895) | 41.9 | 1.45x |
| xl | cuBLAS, unfused attention | 598.82 (584.11..603.28) | 34.118 (33.293..34.315) | 29.3 | 1.01x |
| xl | cuBLAS + our fused attention | 308.62 (304.39..313.13) | 24.246 (23.465..24.324) | 41.2 | 1.43x |

### 7.3 Where the time goes now (`--profile`, 253-token prompt, 128 tokens)
| Phase | Small | XL |
|---|---|---|
| Decode: weight GEMVs + LM head | 84% of kernel time | 92% |
| Decode: attention | 8.6% (was 27–28% for P@V alone in Phase 6) | 4.9% |
| Decode: LayerNorm | 6.4% | 2.7% |
| Prefill: GEMMs | 82% (+ 6% LM head) | 93% |
| Prefill: attention | 10.5% | 5.2% |

Kernel launches per decoded token on Small (Nsight Systems): **256 → 160**. Decode is now dominated by streaming the weights.

### 7.4 What profiling showed, and corrections to Phase 6
| Phase 6 statement | Measurement |
|---|---|
| ~170 kernel launches per token | 256 (Nsight Systems) |
| launch/idle gaps are much of the remaining Small decode time | kernels busy ~2.98 of 3.23 ms untraced (traced span 3.50 ms) → gaps ≈ 8% at most |
| attention cost is QK^T and P@V | P@V 72.7 us vs QK^T 8.4 us vs softmax 2.2 us per layer: for one token P@V ran only n_head × 32 useful threads |
| CPU memory ceiling ≈ 40 GB/s | read test: 20.7 (1 thr), 53 (6), 59 (8), 61 (16–28) GB/s; DDR5-4400 ×2 = 70 GB/s theoretical |
| CPU decode slowdown > 8 threads = bandwidth + fork/join | empty fork/join: 14.8 us (6 thr), 19.4 (8), 56 (28). 123 parallel regions per token → 1.8 → 6.9 ms, vs the observed 13.7 → 20.2 ms: fork/join accounts for most of it |

Not verified (still hypotheses): that narrow 32-column strips were slow because of the hardware prefetcher (Phase 6).

### 7.5 GEMM design sweep (us per call, T=253, weights L2-cold)
| Shape | cuBLAS | 64×64/4×4 (Phase 6) | same, 4 K-slices | 128×128/8×8, 8 K-slices |
|---|---|---|---|---|
| qkv 768×2304 | 73 | 242 | 213 | 129 |
| attnproj 768×768 | 33 | 141 | 74 | 46 |
| fc 768×3072 | 88 | 275 | 253 | 180 (148 with 2 slices) |
| fcproj 3072×768 | 93 | 596 | 297 | 147 |
The occupancy hypothesis for narrow N is confirmed: slicing K alone halves fcproj. The shipped rule targets ~128 blocks.
The tile and slice rule were chosen on these shapes, so they are tuned for GPT-2 on this GPU, not general.

### 7.6 Nsight Compute reports (`bench/ncu_report.py` → `bench/results/ncu_*.csv`)
One real prefill (253 tokens) and the last decode step; warm-up steps excluded; boost clocks, no cache flush between kernels.

**Small, decode, default**
| Kernel | launches | time us | % of time | GB/s | DRAM % of peak | SM % |
|---|---|---|---|---|---|---|
| gemv_splitk_kernel<4> | 48 | 1104.3 | 55.9 | 300 | 88.1 | 4.5 |
| gemv_splitk_kernel<1> | 1 | 469.0 | 23.7 | 330 | 96.6 | 9.7 |
| layernorm_warp_kernel | 25 | 97.1 | 4.9 | 9 | 2.8 | 0.2 |
| attn_decode_partial_kernel | 12 | 90.7 | 4.6 | 220 | 64.8 | 7.9 |
| sum_slices_kernel<3> (*) | 24 | 88.0 | 4.5 | 52 | 15.5 | 0.7 |
| sum_slices_kernel<1> (*) | 12 | 35.6 | 1.8 | 72 | 21.5 | 1.1 |
| sum_slices_kernel<2> (*) | 12 | 34.1 | 1.7 | 79 | 23.5 | 1.5 |

**Small, decode, Phase 6 configuration**
| Kernel | launches | time us | % of time | GB/s | DRAM % of peak | SM % |
|---|---|---|---|---|---|---|
| gemv_splitk_kernel<4> | 48 | 1075.4 | 39.2 | 306 | 89.7 | 4.6 |
| attn_av_kernel | 12 | 694.3 | 25.3 | 25 | 7.4 | 0.4 |
| gemv_splitk_kernel<1> | 1 | 470.1 | 17.1 | 329 | 96.4 | 9.7 |
| sum_slices_kernel<0> (*) | 48 | 135.4 | 4.9 | 69 | 20.5 | 1.0 |
| layernorm_warp_kernel | 25 | 96.9 | 3.5 | 6 | 1.9 | 0.2 |
| bias_add_kernel (*) | 48 | 82.4 | 3.0 | 10 | 3.1 | 0.5 |
| attn_scores_kernel | 12 | 75.6 | 2.8 | 135 | 39.7 | 4.1 |

**Small, prefill, default**
| Kernel | launches | time us | % of time | GB/s | DRAM % of peak | SM % |
|---|---|---|---|---|---|---|
| matmul_regtile_kernel<128, 128, 8, 8, 0> | 48 | 6859.2 | 69.1 | 61 | 17.8 | 56.5 |
| attn_prefill_fused_kernel | 12 | 949.2 | 9.6 | 34 | 10.1 | 56.7 |
| sum_slices_kernel<3> (*) | 24 | 650.0 | 6.6 | 304 | 89.1 | 8.7 |
| gemv_splitk_kernel<1> | 1 | 475.7 | 4.8 | 331 | 96.8 | 9.6 |
| sum_slices_kernel<2> (*) | 12 | 383.5 | 3.9 | 303 | 88.8 | 23.8 |
| sum_slices_kernel<1> (*) | 12 | 366.5 | 3.7 | 309 | 90.7 | 15.6 |

**XL: not collected.** The run was stopped after 10 minutes because the profiled process used 14.5 GB of commit and left the PC
with 1.2 GB free. XL has the `--profile` breakdown in 7.3 instead.

Reading:
- **Decode is DRAM-bound:** the weight GEMVs (about 80% of Small's kernel time) run at 88–97% of the sustained DRAM peak. FP32 decode has little left to gain except by moving fewer bytes.
- **Old P@V kernel:** 25% of Small decode time at only 7% DRAM and 0.4% SM utilization, i.e. idle hardware (12 blocks), which the fused kernel fixed.
- **Prefill GEMM is not DRAM-bound** (about 18% DRAM, 56% SM): the remaining gap to cuBLAS is in the kernel itself.

(*) **Not reliable for these rows.** ncu replays each kernel several times, which distorts kernels that read data the previous
kernel just wrote. Cross-check with Nsight Systems (no replay), Small prefill: sum_slices 455 us vs 1,400 us in ncu; GEMM 7,134 vs
6,859 us and fused attention 888 vs 949 us agree. With ncu's default cache flush the distortion was worse, hence `--cache-control none`.

### 7.7 Not done
- **CUDA Graphs (stretch):** skipped. Gaps bound the possible gain to roughly 7% on Small, less on larger models.

### 7.8 FP16 storage (stretch, 2026-11-30): `--dtype fp16` (weights + KV cache) / `fp16w` (weights only)
All arithmetic stays FP32. Decode, 253-token prompt, median of 5 interleaved runs (`bench/results/fp16_phase7.csv`):

| Model | FP32 default tok/s | FP16 weights only | FP16 weights + KV | FP16 vs FP32 |
|---|---|---|---|---|
| small | 478.5 | 715.0 | 711.3 | 1.49x |
| medium | 181.2 | 294.2 | 299.6 | 1.65x |
| large | 88.7 | 151.2 | 154.9 | 1.75x |
| xl | 46.1 | 81.8 | 83.7 | 1.82x |

Prefill does not change (it is compute-bound, not DRAM-bound). Caching K/V in FP16 adds at most ~2%.

**Quality, 4,000 positions of English prose per model (`verify/check_fp16.py`; control = our FP32 engine)**
| Model | FP32 top-1 vs HF | FP16 top-1 vs HF | Perplexity HF / FP16 | HF top-2 gap at the flips |
|---|---|---|---|---|
| Small | 100% | 99.775% | 19.504 / 19.526 | ≤ 0.0101 |
| Medium | 100% | 99.850% | 11.861 / 11.868 | ≤ 0.0094 |
| Large | 100% | 100% | 12.085 / 12.085 | — |
| XL | 100% | 99.975% | 10.523 / 10.524 | ≤ 0.0003 |

Greedy FP16 vs HF FP32: 15/15 identical on Small, Medium, Large (64 tokens × 5 prompts each); XL not run.

**Acceptance (Q10 FP16 row): top-1 ≥ 99% PASS; per-layer 1e-2 FAIL** (Small 4/5 prompts fail, Medium 5/5, Large 1/5, XL 2/5). The limit
was not changed. Cause:
- *Weights only* vs PyTorch given the same FP16-rounded weights: every tensor passes the strict FP32 limit (Small, Medium; worst 8%), so
  the FP16 weight kernels are exact and the 1e-2 failures against unrounded PyTorch are the rounding itself.
- *With the FP16 KV cache* the strict comparison does not pass (my first "decisive" test was flawed): rounding K/V is discontinuous, so
  FP32 noise can flip a value to the neighbouring FP16 number (0.016 apart near 20). That explanation fits but was not tested directly;
  the FP16-cache attention kernel itself matches the CPU reference on identical inputs (unit tests).

---

## Phase 8 — Final benchmarks (2026-12-01, driver 596.71)

Method (`bench/run_benchmarks.py`, raw data `bench/results/final.csv`, 102 rows): prompts of 16/128/512 tokens, 128 greedy tokens,
3 warm-up + 10 timed runs in one process (CPU: 1 + 3), medians. GPU and PyTorch runs pinned to the P-cores (PyTorch's best case: 5.3 ms on
P-cores vs 11.7 ms on E-cores; ours 2.07–2.11 ms on either). GPU < 45 W before every run (max seen 37 W). PyTorch uses a plain loop with
`logits_to_keep=1` (not compared with `generate()`). An earlier run (2026-11-30, 93 of 102 rows) was discarded as too noisy.

**Correctness:** every FP32 configuration (GPU, CPU, cuBLAS, PyTorch SDPA) produced exactly the tokens of PyTorch eager FP32.
FP16 differs in a few: small pytorch sdpa fp16 prompt 16 (differs at 123); small pytorch sdpa fp16 prompt 128 (differs at 62); small gpu fp16 prompt 128 (differs at 19); medium pytorch sdpa fp16 prompt 128 (differs at 10).

**Noise:** 22 of 102 rows have p90 > 1.10 × median (gpu 2/48, pytorch 15/36, cpu 5/18), marked `*`. None was rerun selectively. During the CPU
runs I also wrote documentation files and ran short status checks on this PC, so treat the CPU rows as the least precise.

### 8.1 Generation (decode), tokens/s by prompt length
| Model | Backend | 16 | 128 | 512 |
|---|---|---|---|---|
| small | pytorch eager fp32 | 145.8 | 146.4 | 147.5 |
| small | pytorch sdpa fp32 | 160.0 \* | 172.2 | 184.5 |
| small | pytorch sdpa fp16 | 179.9 | 178.2 | 182.5 |
| small | gpu naive (Phase 5) | 225.8 | 209.0 | 170.0 |
| small | gpu default fp32 | 479.7 | 474.8 | 449.6 |
| small | gpu fp16 | 654.5 | 670.2 | 662.2 |
| small | gpu cublas fp32 | 466.2 | 464.5 | 428.7 |
| small | cpu serial | 32.0 | 31.9 | 26.0 |
| small | cpu openmp 8 | 78.0 \* | 60.7 | 68.3 \* |
| small | cpu openmp 28 | 42.6 | 37.6 | 29.9 |
| medium | pytorch eager fp32 | 83.5 | 83.4 | 83.1 \* |
| medium | pytorch sdpa fp32 | 88.7 | 107.0 | 100.7 |
| medium | pytorch sdpa fp16 | 100.3 | 102.2 | 96.3 \* |
| medium | gpu naive (Phase 5) | 93.0 | 91.4 | 74.8 |
| medium | gpu default fp32 | 174.5 | 183.3 | 176.0 |
| medium | gpu fp16 | 301.1 | 298.8 | 295.0 |
| medium | gpu cublas fp32 | 172.4 | 171.3 | 172.5 |
| medium | cpu serial | 11.2 | 12.1 | 10.5 |
| medium | cpu openmp 8 | 22.9 \* | 23.4 | 18.8 |
| medium | cpu openmp 28 | 13.6 | 15.3 | 12.7 |
| large | pytorch eager fp32 | 51.4 \* | 55.6 | 60.0 |
| large | pytorch sdpa fp32 | 67.8 \* | 67.5 | 56.8 \* |
| large | pytorch sdpa fp16 | 64.5 | 65.5 | 73.3 |
| large | gpu naive (Phase 5) | 50.0 | 48.5 | 42.5 |
| large | gpu default fp32 | 86.9 | 85.7 | 86.4 |
| large | gpu fp16 | 148.4 | 147.6 | 150.5 |
| large | gpu cublas fp32 | 85.6 | 84.2 | 84.7 |
| xl | pytorch eager fp32 | 38.8 | 38.0 | 37.7 |
| xl | pytorch sdpa fp32 | 39.1 | 37.8 | 33.3 |
| xl | pytorch sdpa fp16 | 46.2 | 48.7 | 51.5 |
| xl | gpu naive (Phase 5) | 29.1 | 28.1 | 25.1 |
| xl | gpu default fp32 | 44.5 | 46.3 | 43.0 |
| xl | gpu fp16 | 80.7 | 84.2 | 78.2 |
| xl | gpu cublas fp32 | 43.7 | 45.6 | 42.1 |

### 8.2 Prompt processing (prefill), tokens/s by prompt length
| Model | Backend | 16 | 128 | 512 |
|---|---|---|---|---|
| small | pytorch eager fp32 | 2,054 \* | 16,428 \* | 44,204 |
| small | pytorch sdpa fp32 | 2,467 \* | 20,189 | 49,195 |
| small | pytorch sdpa fp16 | 2,517 \* | 20,042 \* | 89,962 \* |
| small | gpu naive (Phase 5) | 3,412 | 7,701 | 7,273 |
| small | gpu default fp32 | 4,158 | 26,909 | 32,997 |
| small | gpu fp16 | 4,501 | 29,023 | 33,258 |
| small | gpu cublas fp32 | 6,731 \* | 36,468 \* | 41,829 |
| small | cpu serial | 152.6 | 242.3 | 213.4 |
| small | cpu openmp 8 | 413.0 \* | 1,143 | 1,533 |
| small | cpu openmp 28 | 304.4 | 1,289 \* | 1,276 |
| medium | pytorch eager fp32 | 1,150 | 10,343 | 13,320 |
| medium | pytorch sdpa fp32 | 1,348 \* | 12,194 \* | 15,541 |
| medium | pytorch sdpa fp16 | 1,403 | 12,442 | 45,141 \* |
| medium | gpu naive (Phase 5) | 1,303 | 2,438 | 2,287 |
| medium | gpu default fp32 | 1,268 | 8,754 | 9,843 |
| medium | gpu fp16 | 1,343 | 8,942 | 10,021 |
| medium | gpu cublas fp32 | 2,542 | 13,335 | 13,990 |
| medium | cpu serial | 38.4 | 55.4 | 57.5 |
| medium | cpu openmp 8 | 120.5 | 291.8 \* | 321.3 |
| medium | cpu openmp 28 | 81.1 | 311.3 | 361.3 |
| large | pytorch eager fp32 | 687.5 \* | 5,484 | 5,709 |
| large | pytorch sdpa fp32 | 1,028 \* | 5,831 | 6,509 |
| large | pytorch sdpa fp16 | 937.5 \* | 7,344 | 27,615 |
| large | gpu naive (Phase 5) | 668.0 | 1,022 | 1,026 |
| large | gpu default fp32 | 572.8 | 3,950 | 4,769 |
| large | gpu fp16 | 592.9 | 4,055 | 4,825 |
| large | gpu cublas fp32 | 1,213 | 5,699 | 6,429 |
| xl | pytorch eager fp32 | 558.4 | 2,837 | 2,951 |
| xl | pytorch sdpa fp32 | 569.4 | 2,933 | 3,257 |
| xl | pytorch sdpa fp16 | 737.5 | 5,146 \* | 13,794 |
| xl | gpu naive (Phase 5) | 353.7 | 497.3 | 477.8 |
| xl | gpu default fp32 | 279.3 | 2,012 | 2,147 |
| xl | gpu fp16 | 284.6 | 2,082 | 2,213 |
| xl | gpu cublas fp32 | 645.4 | 3,047 | 3,083 |

### 8.3 Compared with PyTorch
| Model | Decode: ours FP32 / best PyTorch FP32 (16, 128, 512) | Decode: ours FP16 / PyTorch FP16 | Prefill 512: PyTorch SDPA FP32 / ours FP32 | Prefill 512: PyTorch FP16 / ours FP16 |
|---|---|---|---|---|
| small | 3.00x, 2.76x, 2.44x | 3.64x, 3.76x, 3.63x | 1.49x | 2.70x |
| medium | 1.97x, 1.71x, 1.75x | 3.00x, 2.92x, 3.06x | 1.58x | 4.50x |
| large | 1.28x, 1.27x, 1.44x | 2.30x, 2.25x, 2.05x | 1.36x | 5.72x |
| xl | 1.14x, 1.22x, 1.14x | 1.75x, 1.73x, 1.52x | 1.52x | 6.23x |

### 8.4 Bandwidth while generating, GB/s (128-token prompt; analytic: bytes a token must read ÷ step time)
| Model | PyTorch SDPA | ours naive (Phase 5) | ours default | % of 302 GB/s | ours FP16 |
|---|---|---|---|---|---|
| small | 88 | 106 | 242 | 80% | 171 |
| medium | 156 | 133 | 266 | 88% | 217 |
| large | 213 | 153 | 271 | 90% | 233 |
| xl | 239 | 178 | 294 | 97% | 267 |

Reading:
- **At equal precision we generate faster than PyTorch at every size** (PyTorch FP16 beats our FP32 on XL), 2.4–3.0x on Small down to 1.1–1.2x on XL in FP32. Likely reason (consistent with the
  P-core/E-core test and the bandwidth column, not separately proven): PyTorch's per-token launch overhead matters on small models, while large
  models are limited by memory bandwidth for everyone.
- **PyTorch processes prompts faster than we do** (Medium/Large/XL at every length, Small at 512; we win on Small at 16 and 128 in FP32): 1.4–1.6x in FP32 at 512 tokens and 2.7–6.2x in FP16 (it computes in FP16; we only store FP16).
  Our GEMM is also behind cuBLAS (see `gpu cublas fp32`). We win prefill only on Small at 16 and 128 tokens.
- **Very short prompts:** at 16 tokens our prefill is slower than the naive kernels' on Large (573 vs 668 tok/s) and XL (279 vs 354), and about equal on
  Medium (1,268 vs 1,303). Likely cause, not tested: the 128x128-tile GEMM was tuned at T >= 253 and wastes work on 16 rows. Choosing the kernel by
  prompt length might fix it; not done.
- **Our own GEMV is on par with cuBLAS** for generation; FP32 decode uses 79–97% of the measured memory bandwidth.
- **CPU:** one thread 32 tok/s (Small, 128), so GPU FP32 is 14.9x and FP16 21x faster; the best OpenMP setting is 8 threads for generating.

Figures: `bench/results/figures/fig1..fig6` (PNG + PDF), drawn by `bench/plots.py`.
