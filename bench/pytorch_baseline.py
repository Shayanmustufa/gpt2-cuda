"""F10 — PyTorch baseline (decision Q25): HF GPT-2 on the same GPU, KV cache, greedy, TF32 disabled, not compiled.

Owner: all members (F10)

Same protocol and same definitions as our engine:
  prefill = prompt forward + pick first token + token on the host (time to first token)
  decode  = one token in, one token out, token on the host
It uses a plain loop (no generate()) and logits_to_keep=1, which is FASTER for PyTorch than generate() with full logits, so the
comparison does not handicap the baseline. Two attention implementations: "eager" (the reference used for correctness) and
"sdpa" (the library default, uses fused attention kernels).

Called by run_benchmarks.py; prints one JSON line per run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import ROOT, verify_common  # noqa: E402,F401


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=13)
    ap.add_argument("--attn", choices=("eager", "sdpa"), default="sdpa")
    ap.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    a = ap.parse_args()
    from transformers import GPT2LMHeadModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = GPT2LMHeadModel.from_pretrained(ROOT / "models" / "hf" / f"gpt2-{a.model}", attn_implementation=a.attn,
                                            dtype=torch.float32 if a.dtype == "fp32" else torch.float16).cuda().eval()
    prompt = torch.tensor([[int(x) for x in a.ids.split(",")]], device="cuda")
    for _ in range(a.repeat):
        torch.cuda.synchronize()
        toks, steps = [], []
        t0 = time.perf_counter()
        res = model(prompt, use_cache=True, logits_to_keep=1)
        tok = res.logits[0, -1].argmax()
        toks.append(tok.item())  # .item() synchronizes
        prefill = (time.perf_counter() - t0) * 1e3
        past = res.past_key_values
        while len(toks) < a.max_new:
            t0 = time.perf_counter()
            res = model(tok.view(1, 1), past_key_values=past, use_cache=True, logits_to_keep=1)
            past = res.past_key_values
            tok = res.logits[0, -1].argmax()
            toks.append(tok.item())
            steps.append((time.perf_counter() - t0) * 1e3)
        print(json.dumps({"prefill_ms": prefill, "step_ms": steps, "tokens": toks, "prompt_len": prompt.shape[1]}), flush=True)


if __name__ == "__main__":
    main()
