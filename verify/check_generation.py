"""F9 — End-to-end greedy decoding check: our executable vs HF GPT-2 (decision Q10).

Owner: Syed Farhan Ali (F9)

For each prompt in verify/prompts.json:
  * reference: HF GPT-2 FP32 with KV cache, plain argmax loop (no EOS stopping, no logits processors)
  * ours: <exe> --ids ... --greedy --ignore-eot --max-new N --json --quiet
Pass: identical tokens. A divergence is tolerated only at a near-tie: the reference's top-2 logit gap at
that step < --tie-gap (default 1e-3), because ~1e-4 numerical differences can legitimately flip such a choice.

Usage:  python verify/check_generation.py --exe build/Release/bin/gpt2_cpu.exe --model small [--max-new 64]
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SIZES, load_hf_model, load_prompts, prompt_ids  # noqa: E402


@torch.no_grad()
def hf_greedy(model, ids: list[int], n: int, device: str) -> tuple[list[int], list[float]]:
    """Returns generated tokens and the top-2 logit gap at every step."""
    out, gaps = [], []
    past = None
    inp = torch.tensor([ids], device=device)
    for _ in range(n):
        res = model(inp, past_key_values=past, use_cache=True)
        past = res.past_key_values
        logits = res.logits[0, -1]
        top2 = torch.topk(logits, 2)
        tok = int(torch.argmax(logits))  # first index on ties, like our argmax
        out.append(tok)
        gaps.append(float(top2.values[0] - top2.values[1]))
        inp = torch.tensor([[tok]], device=device)
    return out, gaps


def run_ours(exe: Path, model_path: Path, ids: list[int], n: int, extra: list[str]) -> list[int]:
    cmd = [str(exe), "--model", str(model_path), "--ids", ",".join(map(str, ids)), "--greedy", "--ignore-eot",
           "--max-new", str(n), "--json", "--quiet", *extra]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"{exe.name} failed ({res.returncode}): {res.stderr.strip()}")
    line = [l for l in res.stdout.splitlines() if l.startswith("{")][-1]
    return json.loads(line)["tokens"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--model", choices=SIZES, default="small")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--tie-gap", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args for the exe")
    a = ap.parse_args()

    model = load_hf_model(a.model, a.device)
    model_path = ROOT / "models" / "bin" / f"gpt2-{a.model}.bin"
    # All references first, then free the HF model: for XL the two models do not reliably fit side by side
    # (Windows counts GPU allocations against the system commit limit).
    refs = []
    for p in load_prompts():
        ids = prompt_ids(p["text"])
        refs.append((p, ids, *hf_greedy(model, ids, a.max_new, a.device)))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_ok = True
    for p, ids, ref, gaps in refs:
        t0 = time.time()
        ours = run_ours(a.exe, model_path, ids, a.max_new, a.extra)
        dt = time.time() - t0
        div = next((i for i, (x, y) in enumerate(zip(ref, ours)) if x != y), None)
        if div is None and len(ours) == len(ref):
            status = "MATCH"
        elif div is not None and gaps[div] < a.tie_gap:
            status = f"near-tie divergence at step {div} (top-2 gap {gaps[div]:.2e}) -> accepted"
        else:
            status = f"MISMATCH at step {div} (top-2 gap {gaps[div]:.2e})" if div is not None else "LENGTH MISMATCH"
            all_ok = False
        print(f"[{a.model}/{p['name']:<6}] prompt {len(ids):>3} tok, {len(ours)} generated, "
              f"min top-2 gap {min(gaps):.2e} | {status} | ours {dt:.1f}s")
    print("PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
