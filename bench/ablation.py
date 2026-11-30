"""F10 — Phase 7 ablation: add one optimization at a time, all measured in the same session.

Owner: all members (F10)

Variants are INTERLEAVED (round-robin over repetitions, each in a fresh process) so clock/thermal drift hits all of them
equally. Reported: median over repetitions of (prefill ms, median decode step ms), plus the min..max spread, so a
difference smaller than the spread is visibly not a result.

Usage:  python bench/ablation.py [--sizes small xl] [--reps 5]
Output: bench/results/ablation_phase7.csv + Markdown table.
"""
from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import decode_ms, long_prompt_ids, run_json, write_csv  # noqa: E402

VARIANTS = {
    "Phase 6 (unfused)": ["--matmul", "tiled_reg", "--attention", "unfused", "--no-fuse"],
    "+ fused attention": ["--matmul", "tiled_reg", "--no-fuse"],
    "+ fused epilogues": ["--matmul", "tiled_reg"],
    "+ K-sliced GEMM (default)": [],
    "default + FP16": ["--dtype", "fp16"],
    "cuBLAS, unfused attention": ["--matmul", "cublas", "--attention", "unfused"],
    "cuBLAS + our fused attention": ["--matmul", "cublas"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="*", default=["small", "medium", "large", "xl"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--prompt-len", type=int, default=0, help="repeat the long prompt to this length (0 = 253 tokens)")
    ap.add_argument("--out", default="ablation_phase7.csv")
    a = ap.parse_args()
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                            text=True).stdout.strip()
    ids = long_prompt_ids()
    if a.prompt_len:
        ids = (ids * (a.prompt_len // len(ids) + 1))[: a.prompt_len]
    base = ["--ids", ",".join(map(str, ids)), "--max-new", str(a.max_new), "--greedy", "--ignore-eot"]
    print(f"\n### Ablation — prompt {len(ids)} tok, {a.max_new} greedy tokens, median of {a.reps} interleaved runs, "
          f"driver {driver}\n")
    print("| Model | Variant | Prefill ms (min..max) | Prefill tok/s | Decode ms/tok (min..max) | Decode tok/s | Decode vs Phase 6 |")
    print("|---|---|---|---|---|---|---|")
    rows = []
    for size in a.sizes:
        run_json("gpt2.exe", ["--model", size, "--ids", "464", "--max-new", "4", "--greedy"])  # warm the file cache
        pre: dict[str, list[float]] = {v: [] for v in VARIANTS}
        dec: dict[str, list[float]] = {v: [] for v in VARIANTS}
        for _ in range(a.reps):
            for v, extra in VARIANTS.items():
                r = run_json("gpt2.exe", ["--model", size, *base, *extra])
                pre[v].append(r["prefill_ms"])
                dec[v].append(decode_ms(r))
        ref = statistics.median(dec["Phase 6 (unfused)"])
        for v in VARIANTS:
            p, d = statistics.median(pre[v]), statistics.median(dec[v])
            print(f"| {size} | {v} | {p:.2f} ({min(pre[v]):.2f}..{max(pre[v]):.2f}) | {len(ids) * 1000 / p:.0f} | "
                  f"{d:.3f} ({min(dec[v]):.3f}..{max(dec[v]):.3f}) | {1000 / d:.1f} | {ref / d:.2f}x |", flush=True)
            rows.append([driver, size, v, len(ids), f"{p:.4f}", f"{min(pre[v]):.4f}", f"{max(pre[v]):.4f}", f"{d:.4f}",
                         f"{min(dec[v]):.4f}", f"{max(dec[v]):.4f}"])
    path = write_csv(a.out, ["driver", "model", "variant", "prompt_len", "prefill_ms", "prefill_min", "prefill_max",
                             "decode_ms", "decode_min", "decode_max"], rows)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
