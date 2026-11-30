# 02 — Development Environment (verified 2026-11-17 on this machine)

The project is built and run **only on this PC** (decision Q6). Project root: **`D:\PDC_PROJECT`**.

## Hardware (measured)
| Item | Value | Source |
|---|---|---|
| GPU | **NVIDIA RTX 4000 Ada Generation**, 20,475 MiB | `deviceQuery` |
| Compute capability | **8.9** → compile with `-arch=sm_89` | `deviceQuery` |
| SMs / cores | 48 SMs × 128 = 6,144 CUDA cores | `deviceQuery` |
| Max GPU clock | 2,175 MHz | `deviceQuery` |
| Memory | GDDR6, 160-bit bus, 9,001 MHz (18 Gbps effective) | `deviceQuery` |
| L2 cache | **40 MB** (41,943,040 bytes) | `deviceQuery` |
| Max threads | 1,024 / block, 1,536 / SM; 65,536 registers / block; warp = 32 | `deviceQuery` |
| **Theoretical DRAM bandwidth** | 18 Gbps × 160 bit ÷ 8 = **360 GB/s** | computed |
| **Measured device→device bandwidth** | **~302 GB/s** (32 MB copy; 283–296 GB/s in shmoo at 54–67 MB) = ~84% of theoretical | `bandwidthTest` |
| Host↔device (PCIe) | H→D 23.2 GB/s, D→H 25.5 GB/s | `bandwidthTest` |
| **FP32 peak** | 6,144 × 2 FLOP × 2.175 GHz ≈ **26.7 TFLOPS** | computed |
| Driver | **Since 2026-11-30: 596.71 (CUDA 13.2 runtime); counters were blocked after the update and work again.** Phases 0–6 were measured on **571.59**, supports CUDA runtime ≤ **12.8**. Driver was **not** changed by the toolkit install | `nvidia-smi` |
| CPU | Intel Core i7-14700 — 20 cores (8P + 12E), 28 threads, AVX2 (no AVX-512) | WMI |
| RAM | 31.7 GB | WMI |

**Use these numbers in F10:** treat ~302 GB/s as the *achievable* bandwidth peak and 360 GB/s as the *theoretical* peak.

**Hybrid CPU note:** P-cores and E-cores run at different speeds, so OpenMP scaling won't be linear above 8 threads.

**Decode ceiling (back-of-envelope):** batch=1 decode reads every weight once per token.
GPT-2 Small FP32 ≈ 0.5 GB (+ 0.15 GB for the transposed LM head, read instead of wte) ⇒ at ~300 GB/s ≈ **~2 ms/token, ~500 tok/s at most**.
XL ≈ 6.2 GB ⇒ ~21 ms/token, ~48 tok/s at most. The 40 MB L2 can't hold the weights.

## Toolchain (installed 2026-11-17)
| Item | Version / path | Status |
|---|---|---|
| CUDA Toolkit | **12.8.0** (nvcc V12.8.61), `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8`; `CUDA_PATH` set machine-wide | ✅ |
| CUDA components | nvcc, cudart, cuBLAS (+dev), cuRAND (+dev), NVRTC, CUPTI, NVTX, sanitizer, thrust, demo_suite (deviceQuery, bandwidthTest), occupancy calculator, VS integration | ✅ |
| Installer | `D:\PDC_PROJECT\tools\installers\cuda_12.8.0_windows_network.exe` (NVIDIA-signed), silent install of selected components, no driver | — |
| **Nsight Systems** | **2024.6.2** (`C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2`) | ✅ works without admin |
| **Nsight Compute** | **2025.1.0** (`C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.0\ncu.bat`) | ✅ works **without admin** since 2026-11-17 (after `RmProfilingAdminOnly=0` + reboot, Q7). Re-test: saxpy kernel profiled, 29.9 µs, DRAM throughput 90.7% of peak |
| Host compiler | **MSVC 14.44** (cl 19.44.35221, `_MSC_VER=1944`, VS 2022 v143 toolset inside VS Build Tools 2026) | ✅ |
| Activation | `"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44` | ✅ |
| MSVC 14.50 (VS 2026 default) | Also installed; **not** supported by nvcc 12.8, so don't use it | ⚠️ |
| OpenMP | MSVC `/openmp:llvm` → 28 threads detected | ✅ |
| CMake / Ninja | 4.4.5 / 1.13.2, inside `.venv\Scripts` | ✅ |
| Windows SDK | 10.0.26100.0 | ✅ |
| git | 2.52.0; repo initialized at `D:\PDC_PROJECT` (branch `main`, no commits yet) | ✅ |

**Smoke test (2026-11-17):** `nvcc -arch=sm_89 -Xcompiler /openmp:llvm` + cuBLAS: a test kernel, a cuBLAS `Sdot` and an OpenMP region all gave correct results.

**PATH gotchas:**
- Shells opened before the install don't have CUDA `bin` on PATH. The build script uses absolute paths.
- `vcvars64.bat` needs `C:\Program Files (x86)\Microsoft Visual Studio\Installer` on PATH, or it prints a harmless `vswhere` error.
- Running built executables needs CUDA `bin` on PATH for `cublas64_12.dll`.

## Python (project venv)
| Item | Value |
|---|---|
| venv | `D:\PDC_PROJECT\.venv` (created with `--system-site-packages` to reuse system torch) |
| Python | 3.11.9 |
| torch | 2.6.0+cu124 (system site-packages), CUDA available ✅ |
| transformers | **5.23.0** ✅ |
| tiktoken | **0.14.0** ✅ (`gpt2` encoding: "Hello world" → [15496, 995]) |
| huggingface_hub / safetensors | 2.4.0 / installed ✅ |
| Cache env vars | Set `HF_HOME=D:\PDC_PROJECT\cache\hf` and `PIP_CACHE_DIR=D:\PDC_PROJECT\cache\pip` (scripts set `HF_HOME` themselves) |

## Models (downloaded 2026-11-17 by `tools/download_models.py`)
| Model | Path | Size |
|---|---|---|
| GPT-2 Small | `models/hf/gpt2-small/` | 0.55 GB |
| GPT-2 Medium | `models/hf/gpt2-medium/` | 1.52 GB |
| GPT-2 Large | `models/hf/gpt2-large/` | 3.25 GB |
| GPT-2 XL | `models/hf/gpt2-xl/` | 6.43 GB |

Each folder holds: `model.safetensors`, `config.json`, `generation_config.json`, `vocab.json`, `merges.txt`, `tokenizer.json`, `tokenizer_config.json`.

## Disk
| Drive | Notes |
|---|---|
| C: | ~11 GB free before the install. CUDA + Nsight live here (installer default). Don't store project data here |
| D: | ~1.6 TB free. **All project files, models, caches, venv**. Physical disk: **Seagate ST2000DM008 2 TB SATA HDD** → cold sequential reads ≈ 0.2 GB/s (C: is a Samsung PM9F1 NVMe SSD) |

## WSL2 (not used)
Ubuntu 26.04 is present with GPU passthrough, but decision Q5 moved development to native Windows. Kept only as a fallback.
