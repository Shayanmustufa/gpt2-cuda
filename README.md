# GPT-2 Inference Engine from Scratch in CUDA C++

GPT-2 (Small, Medium, Large, XL) running entirely on our own CUDA kernels: tokenizer, matrix multiply, attention, KV cache and sampling.
PyTorch is used only to check correctness and to compare speed. PDC course project, FAST NUCES Karachi: Saad Hussain, Shayan Mustafa, Syed Farhan Ali.

- **New to the project?** Read [docs/08-learn-the-project.pdf](docs/08-learn-the-project.pdf).
- **No NVIDIA GPU?** Run it on Google Colab: [docs/09-google-colab.md](docs/09-google-colab.md), notebook in `notebooks/`.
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

## 2. Set up on Windows from a fresh clone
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

## 3. Set up on Ubuntu
**Not yet tested on a real Ubuntu machine.** What was checked: the CPU programs and the tokenizer compile and run with GCC (on Windows), and the install
steps follow NVIDIA's CUDA 12.8 guide. The GPU code has only been compiled on Windows so far.

Needs: Ubuntu **22.04 or 24.04** (CUDA 12.8 supports these, with GCC 6-14; newer Ubuntu versions ship a newer GCC), an NVIDIA GPU, an x86-64 CPU with AVX2, and
~25 GB of disk for all four models.

**Step 1 - driver.** `nvidia-smi` must work and show driver 570.26 or newer. If not: `sudo ubuntu-drivers install`, then reboot.
In WSL 2, skip this: install the NVIDIA driver on Windows only, never inside WSL.

**Step 2 - tools and CUDA 12.8.** The repository name is `ubuntu2404` or `ubuntu2204`; in WSL 2 use `wsl-ubuntu`.
```bash
sudo apt-get update
sudo apt-get install -y build-essential git wget python3-venv python3-pip
REPO=ubuntu2404
wget https://developer.download.nvidia.com/compute/cuda/repos/$REPO/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-8          # toolkit only, does not change the driver
echo 'export PATH=/usr/local/cuda-12.8/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
nvcc --version                                     # must say release 12.8
```
**Step 3 - project and models.** The repository is private, so sign in to GitHub first (for example with `gh auth login`).
```bash
git clone https://github.com/Shayanmustufa/gpt2-cuda.git
cd gpt2-cuda
python3 -m venv .venv
source .venv/bin/activate                          # once per terminal
pip install numpy safetensors huggingface_hub tiktoken transformers cmake ninja matplotlib
python tools/download_models.py small              # or: small medium large xl
python tools/export_weights.py small
python tools/export_tokenizer.py
```
**Step 4 - build.** (`build.ps1` and `env.ps1` are for Windows only.)
```bash
cmake -S . -B build/Release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native   # native = the GPU in this PC
cmake --build build/Release
```
**Step 5 - run.** Same options as in section 1; the programs have no `.exe`. Run from the `gpt2-cuda` folder.
```bash
./build/Release/bin/gpt2 --model small --prompt "Once upon a time" --max-new 60 --temperature 0.8
./build/Release/bin/gpt2 --model small --prompt "The capital of France is" --max-new 20 --greedy
./build/Release/bin/gpt2_cpu_omp --threads 8 --prompt "Hello" --max-new 20
```
**Step 6 - check.**
```bash
./build/Release/bin/test_kernels
./build/Release/bin/test_sampling
./build/Release/bin/test_tokenizer
pip install torch                                  # with CUDA; only for the comparison below
python verify/check_generation.py --exe build/Release/bin/gpt2 --model small
```
Still Windows-only (they use `.exe` names or Windows functions): the timing scripts in `bench/`, `verify/check_sampling.py`, `verify/check_fp16.py`,
`tests/test_prompt_file.py` and `tools/md_to_pdf.py`.

## 4. Check that it is correct (Windows commands)
```powershell
.\build\Release\bin\test_kernels.exe       # 294 kernel tests (GPU vs CPU)
.\build\Release\bin\test_sampling.exe      # 3,200 sampler draws (GPU vs CPU)
.\build\Release\bin\test_tokenizer.exe     # vs tiktoken
python tests\test_prompt_file.py           # prompt files
python verify\check_generation.py --exe build\Release\bin\gpt2.exe --model small      # same text as Hugging Face
python verify\dump_reference.py --model small --all                                   # layer by layer vs PyTorch
python verify\check_layers.py --exe build\Release\bin\gpt2.exe --model small --fused
```

## 5. Measure performance (Windows commands)
```powershell
.\build\Release\bin\bench_kernels.exe              # single kernels
python bench\run_benchmarks.py --models small      # vs CPU and PyTorch (waits for an idle GPU; close other programs)
python bench\plots.py                              # figures -> bench\results\figures
```

## 6. Folders
| Folder | Contents |
|---|---|
| `src/kernels` | CUDA kernels (matmul, attention, LayerNorm, sampling, ...) |
| `src/engine`, `src/loader`, `src/tokenizer`, `src/cpu`, `src/apps` | Generation loop, weight loading, tokenizer, CPU version, programs |
| `tests`, `verify`, `bench` | Unit tests, PyTorch comparisons, benchmarks + results |
| `tools` | Download, export and PDF scripts |
| `notebooks` | Google Colab notebook |
| `docs`, `report` | Decisions, plan, results, learning guide; LaTeX report (`report/main.pdf`; rebuild: `report/make_tables.py`, then `pdflatex main.tex` three times inside `report`) |
| `models`, `cache`, `build`, `.venv` | Not in git (large or generated) |

## 7. Known limits
- One prompt at a time, at most 1024 tokens in total.
- At equal precision we generate faster than PyTorch, but **PyTorch processes prompts faster** on Medium, Large and XL, and on Small at 512 tokens
  (1.4-1.6x at 512 tokens in FP32, more in FP16).
- FP16 picks the same top token as PyTorch FP32 at least 99.7% of the time, but fails our strict per-layer limit, so FP32 is the default.

## 8. Problems
| Message | Fix |
|---|---|
| `cannot open weights file` | Run from the project folder; export the model first (section 2) |
| Nothing happens, or a missing `cublas64_12.dll` | Run `. .\env.ps1` in this window first |
| `out of memory` (XL) | Close other programs, especially WSL/Docker; try `--dtype fp16` |
| `--dtype fp16 needs ...` | FP16 works only with `--matmul tiled_regk --attention fused` (the defaults) |
| Ubuntu: `unsupported GNU version` | GCC is newer than 14: `sudo apt-get install g++-13`, delete `build/`, configure again with `-DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13` |
| Ubuntu: `libcublas.so.12` not found | Set `LD_LIBRARY_PATH` (section 3, step 2) |
| `env.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then try again |
