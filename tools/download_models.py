"""Download pretrained GPT-2 checkpoints (all four sizes) from Hugging Face into models/hf/<name>.

Only the files we need are fetched: safetensors weights, config, and tokenizer files
(vocab.json / merges.txt are used later to export the BPE tables for the C++ tokenizer).

Usage:  .venv\\Scripts\\python.exe tools\\download_models.py [small medium large xl]
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))

from huggingface_hub import snapshot_download  # noqa: E402  (HF_HOME must be set first)

MODELS = {
    "small": "openai-community/gpt2",
    "medium": "openai-community/gpt2-medium",
    "large": "openai-community/gpt2-large",
    "xl": "openai-community/gpt2-xl",
}
FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
]


def main() -> None:
    sizes = sys.argv[1:] or list(MODELS)
    for size in sizes:
        repo = MODELS[size]
        dest = ROOT / "models" / "hf" / f"gpt2-{size}"
        t0 = time.time()
        print(f"[{size}] downloading {repo} -> {dest}", flush=True)
        snapshot_download(repo_id=repo, local_dir=dest, allow_patterns=FILES)
        total = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
        print(f"[{size}] done: {total / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
