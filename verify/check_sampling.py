"""F9 — Sampled generation: GPU executable vs CPU executable with the same seed.

Owner: Syed Farhan Ali (F9)

Both backends draw the same uniform per token on the host (decision Q22) and implement identical sampling
semantics (kernel-level equality is unit-tested by test_sampling.exe). End to end, the two backends' logits
differ by ~1e-4, so a sampled token can legitimately differ only if u lands within ~1e-4 of a CDF boundary,
which is rare. We report identical sequences and the first divergence otherwise.

Usage:  python verify/check_sampling.py [--model small] [--max-new 64]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SIZES, load_prompts, prompt_ids  # noqa: E402

BIN = ROOT / "build" / "Release" / "bin"
CONFIGS = [("T=0.8 top-k 40", ["--temperature", "0.8", "--top-k", "40"]),
           ("T=1.0 full vocab", ["--temperature", "1.0", "--top-k", "0"])]
SEEDS = [1, 2, 3]


def run(exe: str, model: str, ids: list[int], n: int, extra: list[str]) -> list[int]:
    cmd = [str(BIN / exe), "--model", model, "--ids", ",".join(map(str, ids)), "--max-new", str(n),
           "--ignore-eot", "--json", "--quiet", *extra]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"{exe} failed: {res.stderr.strip()}")
    return json.loads([l for l in res.stdout.splitlines() if l.startswith("{")][-1])["tokens"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=SIZES, default="small")
    ap.add_argument("--max-new", type=int, default=64)
    a = ap.parse_args()
    same = total = 0
    for p in load_prompts():
        ids = prompt_ids(p["text"])
        for label, extra in CONFIGS:
            for seed in SEEDS:
                args = extra + ["--seed", str(seed)]
                g = run("gpt2.exe", a.model, ids, a.max_new, args)
                c = run("gpt2_cpu.exe", a.model, ids, a.max_new, args)
                total += 1
                div = next((i for i, (x, y) in enumerate(zip(g, c)) if x != y), None)
                if div is None and len(g) == len(c):
                    same += 1
                    status = "identical"
                else:
                    # A CDF-boundary flip picks NEIGHBOURING kept tokens in id order (|id difference| small);
                    # a bug would pick unrelated tokens.
                    status = f"diverge at token {div}: gpu id {g[div]} vs cpu id {c[div]} (|diff| {abs(g[div] - c[div])})"
                print(f"[{a.model}/{p['name']:<6}] {label:<17} seed {seed}: {status}")
    print(f"{same}/{total} sampled sequences identical (GPU vs CPU, {a.max_new} tokens each)")


if __name__ == "__main__":
    main()
