"""Shared helpers for the verification scripts (F9).

Owner: Syed Farhan Ali (F9)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))

SIZES = ("small", "medium", "large", "xl")


def load_prompts() -> list[dict]:
    return json.loads((ROOT / "verify" / "prompts.json").read_text(encoding="utf-8"))


def prompt_ids(text: str) -> list[int]:
    import tiktoken
    return tiktoken.get_encoding("gpt2").encode_ordinary(text)


def load_hf_model(size: str, device: str):
    """HF GPT-2 in strict FP32: eager attention, TF32 disabled (decision Q25 / Q10 reference)."""
    import torch
    from transformers import GPT2LMHeadModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = GPT2LMHeadModel.from_pretrained(ROOT / "models" / "hf" / f"gpt2-{size}",
                                            attn_implementation="eager", dtype=torch.float32)
    return model.to(device).eval()


def write_tensor_dir(out_dir: Path, tensors: list[tuple[str, "np.ndarray"]]) -> None:
    """Same format as the C++ Dumper: <name>.bin raw float32 + manifest.txt lines '<name> <dims...>'."""
    import numpy as np
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "manifest.txt", "w", encoding="utf-8") as m:
        for name, arr in tensors:
            arr = np.ascontiguousarray(arr, dtype="<f4")
            arr.tofile(out_dir / f"{name}.bin")
            m.write(name + " " + " ".join(str(s) for s in arr.shape) + "\n")


def read_tensor_dir(d: Path) -> dict[str, "np.ndarray"]:
    import numpy as np
    out = {}
    for line in (d / "manifest.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, *dims = line.split()
        out[name] = np.fromfile(d / f"{name}.bin", dtype="<f4").reshape([int(x) for x in dims])
    return out
