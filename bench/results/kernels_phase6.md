## Kernel micro-benchmarks — NVIDIA RTX 4000 Ada Generation (median of 15 batches x 20 launches, weights L2-cold)

### GEMM (prefill) — median time, GFLOP/s

| Shape (MxKxN) | naive | tiled 32x32 | tiled_reg 64x64/4x4 | cuBLAS | tiled_reg vs naive | tiled_reg / cuBLAS |
|---|---|---|---|---|---|---|
| Small qkv, T=256 (256x768x2304) | 556 us / 1630 | 433 us / 2095 | 195 us / 4635 | 70 us / 13033 | 2.8x | 36% |
| Small attn-proj, T=256 (256x768x768) | 183 us / 1654 | 150 us / 2013 | 123 us / 2460 | 32 us / 9578 | 1.5x | 26% |
| Small fc, T=256 (256x768x3072) | 707 us / 1709 | 576 us / 2095 | 248 us / 4870 | 88 us / 13749 | 2.8x | 35% |
| Small fc-proj, T=256 (256x3072x768) | 726 us / 1665 | 583 us / 2072 | 483 us / 2503 | 93 us / 12990 | 1.5x | 19% |
| Small fc, T=1024 (1024x768x3072) | 2798 us / 1727 | 2265 us / 2133 | 868 us / 5563 | 386 us / 12529 | 3.2x | 44% |
| XL fc, T=256 (256x1600x6400) | 3093 us / 1695 | 2709 us / 1935 | 1063 us / 4932 | 468 us / 11200 | 2.9x | 44% |
| Small LM head, T=256 (dump mode) (256x768x50257) | 18061 us / 1094 | 10774 us / 1834 | 3936 us / 5020 | 1686 us / 11723 | 4.6x | 43% |

### GEMV (decode, M=1) — median time, effective bandwidth (weights read once)

| Shape (KxN) | weights | naive | split-K | cuBLAS | split-K vs naive |
|---|---|---|---|---|---|
| Small qkv (768x2304) | 7.1 MB | 39.4 us / 180 GB/s | 26.8 us / 264 GB/s | 24.4 us / 290 GB/s | 1.5x |
| Small attn-proj (768x768) | 2.4 MB | 35.9 us / 66 GB/s | 13.8 us / 171 GB/s | 11.5 us / 206 GB/s | 2.6x |
| Small fc (768x3072) | 9.4 MB | 42.0 us / 225 GB/s | 33.8 us / 279 GB/s | 32.5 us / 291 GB/s | 1.2x |
| Small fc-proj (3072x768) | 9.4 MB | 134.2 us / 70 GB/s | 34.7 us / 272 GB/s | 31.9 us / 296 GB/s | 3.9x |
| Small LM head (768x50257) | 154.4 MB | 472.9 us / 326 GB/s | 474.6 us / 325 GB/s | 473.8 us / 326 GB/s | 1.0x |
| XL fc (1600x6400) | 41.0 MB | 132.6 us / 309 GB/s | 129.5 us / 316 GB/s | 133.3 us / 307 GB/s | 1.0x |
| XL fc-proj (6400x1600) | 41.0 MB | 287.9 us / 142 GB/s | 130.3 us / 314 GB/s | 128.1 us / 320 GB/s | 2.2x |
| XL LM head (1600x50257) | 321.6 MB | 997.6 us / 322 GB/s | 991.5 us / 324 GB/s | 981.6 us / 328 GB/s | 1.0x |

### LayerNorm — shared-memory tree vs warp shuffle (+ row cached in smem)

| T x d | tree | warp | speedup |
|---|---|---|---|
| 1 x 768 | 6.0 us | 5.5 us | 1.10x |
| 256 x 768 | 7.3 us | 6.5 us | 1.13x |
| 1024 x 768 | 15.2 us | 12.0 us | 1.26x |
| 1 x 1600 | 5.7 us | 5.6 us | 1.02x |
| 256 x 1600 | 7.6 us | 7.2 us | 1.05x |
| 1024 x 1600 | 19.3 us | 14.9 us | 1.30x |

### Attention (4 kernels) — softmax with tree vs warp-shuffle reductions

| Case | tree | warp | speedup |
|---|---|---|---|
| prefill T=256 (Small) | 337.3 us | 324.8 us | 1.04x |
| prefill T=1024 (Small) | 4676.2 us | 4674.8 us | 1.00x |
| decode at pos 512 (Small) | 65.4 us | 64.5 us | 1.01x |
| prefill T=256 (XL) | 666.1 us | 641.4 us | 1.04x |
| decode at pos 512 (XL) | 73.2 us | 71.5 us | 1.02x |
