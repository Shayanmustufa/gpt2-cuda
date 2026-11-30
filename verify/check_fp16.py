"""F9 — Quality of the FP16 path (decision Q10: >= 99% top-1 agreement with HF FP32).

Owner: Syed Farhan Ali (F9)

Text: English prose shipped with Python (pydoc topics), cut into windows of 1000 tokens. For each window and every position:
  top-1 agreement with HF FP32, mean |logit difference|, KL(HF || ours), and the negative log-likelihood of the actual next
  token. Our FP32 engine is run as the CONTROL: it shows how much of any disagreement is ordinary rounding, not FP16.

Usage:  python verify/check_fp16.py --model small [--windows 4]
Exit code 0 = FP16 top-1 agreement >= 99%.
"""
from __future__ import annotations

import argparse
import gc
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SIZES, load_hf_model, prompt_ids, read_tensor_dir  # noqa: E402


def text_windows(n: int, length: int) -> list[list[int]]:
    src = Path(sys.base_prefix) / "Lib" / "pydoc_data" / "topics.py"
    ns: dict = {}
    exec(src.read_text(encoding="utf-8"), ns)  # a dict literal of documentation strings from the Python install
    ids = prompt_ids("\n".join(v for _, v in sorted(ns["topics"].items())))
    step = (len(ids) - length) // n
    return [ids[i * step: i * step + length] for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=SIZES, default="small")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--length", type=int, default=1000)
    a = ap.parse_args()
    wins = text_windows(a.windows, a.length)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_hf_model(a.model, device)
    ref = []
    with torch.no_grad():
        for w in wins:
            ref.append(model(torch.tensor([w], device=device), use_cache=False).logits[0].float().cpu())
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def stats(get):
        agree = total = 0
        dsum = kl = nll = 0.0
        flips = []
        for w, r in zip(wins, ref):
            o = get(w)
            top_r, top_o = r.argmax(-1), o.argmax(-1)
            agree += int((top_r == top_o).sum())
            total += len(w)
            dsum += float((o - r).abs().mean()) * len(w)
            lr, lo = torch.log_softmax(r.double(), -1), torch.log_softmax(o.double(), -1)
            kl += float((lr.exp() * (lr - lo)).sum())
            tgt = torch.tensor(w[1:])
            nll += float(-lo[:-1].gather(1, tgt[:, None]).sum())
            t2 = torch.topk(r, 2, -1).values
            flips += (t2[:, 0] - t2[:, 1])[top_r != top_o].tolist()
        n_nll = sum(len(w) - 1 for w in wins)
        return agree, total, dsum / total, kl / total, nll / n_nll, flips

    def ours(dtype):
        def get(w):
            out = ROOT / "verify" / "out" / "check_fp16"
            shutil.rmtree(out, ignore_errors=True)
            cmd = [str(ROOT / "build/Release/bin/gpt2.exe"), "--model", a.model, "--ids", ",".join(map(str, w)), "--dump",
                   str(out), "--dump-only", "logits", "--dtype", dtype]
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            if res.returncode:
                sys.exit(f"gpt2.exe failed: {res.stderr.strip()}")
            t = torch.from_numpy(np.array(read_tensor_dir(out)["logits"]))
            shutil.rmtree(out, ignore_errors=True)
            return t
        return get

    n_nll = sum(len(w) - 1 for w in wins)
    ref_nll = sum(float(-torch.log_softmax(r.double(), -1)[:-1].gather(1, torch.tensor(w[1:])[:, None]).sum())
                  for w, r in zip(wins, ref)) / n_nll
    print(f"[{a.model}] {a.windows} windows x {a.length} tokens | HF FP32 NLL {ref_nll:.5f} (perplexity {np.exp(ref_nll):.3f})")
    ok = True
    for dtype in ("fp32", "fp16w", "fp16"):
        agree, total, d, kl, nll, flips = stats(ours(dtype))
        pct = 100 * agree / total
        print(f"  ours {dtype}: top-1 agreement {agree}/{total} = {pct:.3f}% | mean |dlogit| {d:.2e} | KL {kl:.2e} | NLL {nll:.5f} "
              f"(perplexity {np.exp(nll):.3f}) | HF top-2 gap at flips: {'none' if not flips else f'max {max(flips):.4f}'}")
        if dtype == "fp16":
            ok = pct >= 99.0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
