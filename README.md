# GPT-2 Inference Engine from Scratch in CUDA C++

GPT-2 (Small, Medium, Large, XL) running entirely on our own CUDA kernels: tokenizer, matrix multiply, attention, KV cache and sampling.
PyTorch is used only to check correctness and to compare speed. PDC course project: Saad Hussain, Shayan Mustafa, Syed Farhan Ali.

- **New to the project?** Read [docs/08-learn-the-project.pdf](docs/08-learn-the-project.pdf).
- **Results:** [docs/07-results-log.md](docs/07-results-log.md). **All documents:** [docs/README.md](docs/README.md).

## 1. Run it (this PC is already set up)
Open PowerShell:
```powershell
cd D:\PDC_PROJECT      # always run from here: model paths are relative to this folder
. .\env.ps1            # note the dot and the space; once per PowerShell window
.\build\Release\bin\gpt2.exe --model small --prompt "Once upon a time" --max-new 60 --temperature 0.8
```
The text streams as it is generated; the last line shows the speed.

| I want to... | Command (after the two lines above) |
|---|---|
| Get the same answer every time | `.\build\Release\bin\gpt2.exe --prompt "The capital of France is" --max-new 20 --greedy` |
| Use a bigger model | add `--model medium`, `--model large` or `--model xl` |
| Run faster (half-size weights) | add `--dtype fp16` |
| Get different text | add `--seed 123` (any number) |
| Use a long prompt | `.\build\Release\bin\gpt2.exe --prompt-file myprompt.txt --max-new 100` |
| Run on the CPU | `.\build\Release\bin\gpt2_cpu_omp.exe --threads 8 --prompt "Hello" --max-new 20` |
| See where time goes | add `--profile` |
| See the tokens of a text | `.\build\Release\bin\tokenize.exe "Hello world"` |

GPT-2 is a 2019 *text-continuation* model, not a chatbot: give it the start of a text, not a question.

### Models
| `--model` | Parameters | GPU memory (weights) | Generation speed, FP32 / FP16 (tok/s)* |
|---|---|---|---|
| `small` (default) | 124M | 0.7 GB | 475 / 670 |
| `medium` | 355M | 1.6 GB | 183 / 299 |
| `large` | 774M | 3.4 GB | 86 / 148 |
| `xl` | 1558M | 6.6 GB | 46 / 84 |

\* RTX 4000 Ada, 128-token prompt. The first load of a model is slow (about 30 s for XL) because the files are on a hard disk; later loads are fast.

### Options
| Option | Meaning | Default |
|---|---|---|
| `--prompt TEXT`, `--prompt-file FILE`, `--ids 1,2,3` | Input (one is required). A file's byte-order mark and one final line break are ignored | |
| `--max-new N` | Tokens to generate; prompt + N is limited to 1024 | 64 |
| `--greedy` | Always take the most likely token | off |
| `--temperature F` | Lower = safer, higher = wilder | 1.0 |
| `--top-k K` | Choose among the K most likely tokens (0 = all) | 40 |
| `--seed S` | Random seed | 42 |
| `--dtype fp32\|fp16\|fp16w` | Storage: FP16 weights + cache, or FP16 weights only | fp32 |
| `--matmul naive\|tiled\|tiled_reg\|tiled_regk\|cublas` | Matrix kernels | tiled_regk |
| `--attention fused\|unfused` | Attention kernels | fused |
| `--no-fuse` | Separate bias / GELU / residual kernels | off |
| `--profile`, `--json`, `--quiet`, `--repeat N`, `--ignore-eot` | Timing breakdown, machine-readable output, no text, repeat, do not stop at end-of-text | |

## 2. Set up from a fresh clone
Needs: Windows, NVIDIA GPU, CUDA Toolkit 12.8, Visual Studio Build Tools with the **MSVC 14.44** toolset, Python 3.11, ~25 GB of disk for all four models
(Small alone needs ~1.1 GB). `env.ps1` contains the CUDA path and MSVC version, and `CMakeLists.txt` targets `sm_89`; change them for another machine.
```powershell
python -m venv --system-site-packages .venv                     # reuses a system PyTorch if there is one
.\.venv\Scripts\python.exe -m pip install numpy safetensors huggingface_hub tiktoken transformers cmake ninja matplotlib
.\.venv\Scripts\python.exe tools\download_models.py small       # or: small medium large xl
.\.venv\Scripts\python.exe tools\export_weights.py small
.\.venv\Scripts\python.exe tools\export_tokenizer.py
.\build.ps1
```
PyTorch with CUDA is only needed for the verification and comparison scripts.

## 3. Check that it is correct
```powershell
.\build\Release\bin\test_kernels.exe       # 294 kernel tests (GPU vs CPU)
.\build\Release\bin\test_sampling.exe      # 3,200 sampler draws (GPU vs CPU)
.\build\Release\bin\test_tokenizer.exe     # vs tiktoken
python tests\test_prompt_file.py           # prompt files
python verify\check_generation.py --exe build\Release\bin\gpt2.exe --model small      # same text as Hugging Face
python verify\dump_reference.py --model small --all                                   # layer by layer vs PyTorch
python verify\check_layers.py --exe build\Release\bin\gpt2.exe --model small --fused
```

## 4. Measure performance
```powershell
.\build\Release\bin\bench_kernels.exe              # single kernels
python bench\run_benchmarks.py --models small      # vs CPU and PyTorch (waits for an idle GPU; close other programs)
python bench\plots.py                              # figures -> bench\results\figures
```

## 5. Folders
| Folder | Contents |
|---|---|
| `src/kernels` | CUDA kernels (matmul, attention, LayerNorm, sampling, ...) |
| `src/engine`, `src/loader`, `src/tokenizer`, `src/cpu`, `src/apps` | Generation loop, weight loading, tokenizer, CPU version, programs |
| `tests`, `verify`, `bench` | Unit tests, PyTorch comparisons, benchmarks + results |
| `tools` | Download, export and PDF scripts |
| `docs`, `report` | Decisions, plan, results, learning guide; LaTeX report (`report/main.pdf`; rebuild: `report/make_tables.py`, then `pdflatex main.tex` three times inside `report`) |
| `models`, `cache`, `build`, `.venv` | Not in git (large or generated) |

## 6. Known limits
- One prompt at a time, at most 1024 tokens in total.
- At equal precision we generate faster than PyTorch, but **PyTorch processes prompts faster** on Medium, Large and XL, and on Small at 512 tokens
  (1.4-1.6x at 512 tokens in FP32, more in FP16).
- FP16 picks the same top token as PyTorch FP32 at least 99.7% of the time, but fails our strict per-layer limit, so FP32 is the default.

## 7. Problems
| Message | Fix |
|---|---|
| `cannot open weights file` | Run from `D:\PDC_PROJECT`; export the model first (section 2) |
| Nothing happens, or a missing `cublas64_12.dll` | Run `. .\env.ps1` in this window first |
| `out of memory` (XL) | Close other programs, especially WSL/Docker; try `--dtype fp16` |
| `--dtype fp16 needs ...` | FP16 works only with `--matmul tiled_regk --attention fused` (the defaults) |
| `env.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then try again |
