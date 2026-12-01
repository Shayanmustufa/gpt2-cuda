# Run the project on Google Colab

You need a Google account and a browser. Colab lends you a Linux PC with an NVIDIA GPU; nothing is installed on your own PC.

**Easiest way:** use the notebook [`notebooks/gpt2_colab.ipynb`](../notebooks/gpt2_colab.ipynb). It does everything below.
The manual commands are in section 4.

> **Tested or not?** Not yet run on Colab itself. Every code cell was run on our Windows PC in a clean folder (only Colab's upload window was
> replaced), and all checks passed. The engine was also compiled for the T4's architecture (`sm_75`) and passed its tests, but on our RTX 4000 Ada.
> The GPU code has not been compiled on Linux yet.

## 1. Open the notebook
1. On GitHub, open the repository (you need access, it is private) and choose **Code > Download ZIP**. Unzip a copy on your PC.
2. Go to <https://colab.research.google.com>, choose **File > Upload notebook**, and pick `notebooks/gpt2_colab.ipynb` from the unzipped folder.
3. Choose **Runtime > Change runtime type > T4 GPU > Save**. If you get a different NVIDIA GPU, that should work too.

## 2. Run the cells
Run the cells from top to bottom with **Shift+Enter**.

| Step | What it does | What you do |
|---|---|---|
| 1 | Checks the GPU and the CUDA compiler | Nothing |
| 2 | Gets the project | Upload the ZIP from section 1 (or use a token, section 3) |
| 3 | Downloads and converts the models | Tick more models if you want them |
| 4 | Builds the engine | Wait |
| 5 | **Generates text (inference)** | Change the form on the right and run the cell again |
| 6 | Checks correctness | Expect `PASS` on every line |
| 7 | Measures speed | Optional |

Steps 1-4 are needed once per session. Colab deletes the files when the session ends (free sessions last at most 12 hours, and end earlier when idle).

### Inference options (step 5)
| Field | Meaning |
|---|---|
| `prompt` | The start of a text. GPT-2 continues it; it is not a chatbot |
| `model` | `small`, `medium`, `large`, `xl` (select it in step 3 first) |
| `max_new` | Tokens to generate; prompt + new tokens is limited to 1024 |
| `temperature` | Lower = safer, higher = wilder |
| `top_k` | Choose among the K most likely tokens (0 = all) |
| `seed` | Another number gives another text |
| `greedy` | Always the most likely token: same answer every time |
| `dtype` | `fp16` stores weights in half the size and is faster |

In any new cell you can also write:
```python
generate("The meaning of life is", model="small", max_new=80, temperature=0.9, seed=7)
```

### Which models fit?
| Model | Download | Weights on the GPU (FP32) |
|---|---|---|
| small | 0.5 GB | 0.7 GB |
| medium | 1.5 GB | 1.6 GB |
| large | 3.1 GB | 3.4 GB |
| xl | 6.2 GB | 6.6 GB |

A T4 has 16 GB, so all four should fit. Only `small` was run in the notebook test. Each model uses its download size twice on disk.

## 3. Optional: a token instead of the ZIP
Useful if you start new sessions often.
1. GitHub: **Settings > Developer settings > Personal access tokens > Fine-grained tokens > Generate new token**.
   Choose *Only select repositories* > `gpt2-cuda`, and *Repository permissions > Contents: Read-only*. Set an expiry date.
2. Colab: click the **key icon** on the left, add a secret named `GH_TOKEN`, paste the token, and turn on *Notebook access*.
3. Run step 2. It clones the repository without asking for a ZIP.

**Never paste the token into a cell**: it would be saved in the notebook. Colab secrets are private to your account.
Fine-grained tokens cover repositories of the account that creates them, so other group members should use the ZIP.

## 4. Manual setup without the notebook
Upload the ZIP with the folder icon on the left, then run this in a cell (it starts with `%%bash`):
```bash
%%bash
set -e
export PATH=$PATH:/usr/local/cuda/bin
cd /content
unzip -q gpt2-cuda-main.zip
mv gpt2-cuda-main gpt2-cuda
cd gpt2-cuda
pip install -q numpy safetensors huggingface_hub tiktoken transformers cmake ninja
python tools/download_models.py small
python tools/export_weights.py small
python tools/export_tokenizer.py
cmake -S . -B build/Release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_CUDA_COMPILER=$(which nvcc)
cmake --build build/Release
```
Then generate text:
```bash
%%bash
cd /content/gpt2-cuda
./build/Release/bin/gpt2 --model small --prompt "Once upon a time" --max-new 60 --temperature 0.8
./build/Release/bin/gpt2 --model small --prompt "The capital of France is" --max-new 20 --greedy
./build/Release/bin/gpt2_cpu_omp --model small --prompt "Hello" --max-new 20      # CPU version
```

## 5. Problems
| Message | Fix |
|---|---|
| `No GPU` | Runtime > Change runtime type > T4 GPU. Free GPUs are not always available; try later |
| `nvcc was not found` | Check that the runtime is a GPU runtime. Colab's GPU image should include CUDA in `/usr/local/cuda`; look for it with `!ls /usr/local \| grep cuda` |
| `Authentication failed`, `Repository not found` | The token is wrong, expired or lacks access to this repository. Use the ZIP instead |
| `This ZIP does not contain the project` | Upload the file from **Code > Download ZIP**, not a ZIP of a single folder |
| `model '...' is not ready` | Tick it in step 3 and run that cell again |
| `out of memory` | Use a smaller model or `dtype = fp16` |
| Build fails with `no kernel image` or an unknown architecture | Session got another GPU than the one it was built for: delete `build` with `!rm -rf /content/gpt2-cuda/build`, run step 4 again |
| `illegal instruction` (CPU programs) | That Colab CPU has no AVX2; start a new session |
| Everything is gone | The session ended: run steps 1-4 again |

## 6. Colab versions (checked 2026-12-01)
Colab's published GPU image: Ubuntu 24.04, Python 3.13, GCC 13, **CUDA 13.0**. Our other results use CUDA 12.8. To check the difference in
advance, we built with the CUDA 13 rule for template kernels (`-static-global-template-stub=true`) using CUDA 12.8: 294 of 294 kernel tests pass.
Colab changes over time. Sources: [backend-info](https://github.com/googlecolab/backend-info), [Colab FAQ](https://research.google.com/colaboratory/faq.html).

Speeds on Colab are **not comparable** with the report: different GPU and CPU, and a shared machine.
