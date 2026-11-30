"""F10 — End-to-end GPU engine speed per matmul implementation and model size.

Owner: all members (F10)

For each size x --matmul implementation: one warm-up run, then the 253-token 'long' prompt + 128 greedy tokens.
Reports prefill latency/throughput and the median decode step, plus the achieved bandwidth of a decode step
(bytes that must be read per token: transformer weights + transposed LM head + KV cache) vs the measured
302 GB/s device bandwidth.

Usage:  python bench/e2e_gpu.py [--sizes small medium large xl] [--impls naive tiled tiled_reg cublas]
Output: bench/results/e2e_gpu.csv + a Markdown table on stdout.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import decode_ms, long_prompt_ids, run_json, write_csv  # noqa: E402

CFG = {"small": (12, 768), "medium": (24, 1024), "large": (36, 1280), "xl": (48, 1600)}
VOCAB, MEASURED_BW = 50257, 302e9


def bytes_per_decode_token(size: str, ctx_len: int) -> float:
    L, d = CFG[size]
    per_layer = (d * 3 * d + 3 * d) + (d * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d) + 4 * d  # weights+LN
    kv = 2 * L * ctx_len * d  # K and V of every cached position
    return 4.0 * (L * per_layer + d * VOCAB + kv + 2 * d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="*", default=list(CFG))
    ap.add_argument("--impls", nargs="*", default=["naive", "tiled", "tiled_reg", "cublas"])
    ap.add_argument("--max-new", type=int, default=128)
    a = ap.parse_args()
    ids = ",".join(map(str, long_prompt_ids()))
    P = len(ids.split(","))
    rows = []
    print(f"\n### GPU end-to-end — prompt {P} tok, {a.max_new} greedy tokens, median decode step\n")
    print("| Model | --matmul | Prefill ms | Prefill tok/s | Decode ms/tok | Decode tok/s | Decode BW (% of 302 GB/s) |")
    print("|---|---|---|---|---|---|---|")
    for size in a.sizes:
        run_json("gpt2.exe", ["--model", size, "--ids", "464", "--max-new", "4", "--greedy"])  # warm file cache
        for impl in a.impls:
            args = ["--model", size, "--ids", ids, "--max-new", str(a.max_new), "--greedy", "--ignore-eot",
                    "--matmul", impl]
            run_json("gpt2.exe", args)  # warm-up (GPU clocks, cuBLAS init)
            r = run_json("gpt2.exe", args)
            dec = decode_ms(r)
            bw = bytes_per_decode_token(size, P + a.max_new // 2) / (dec / 1e3)
            print(f"| {size} | {impl} | {r['prefill_ms']:.1f} | {P * 1000 / r['prefill_ms']:.0f} | {dec:.2f} | "
                  f"{1000 / dec:.1f} | {bw / 1e9:.0f} GB/s ({100 * bw / MEASURED_BW:.0f}%) |", flush=True)
            rows.append([size, impl, P, a.max_new, f"{r['prefill_ms']:.3f}", f"{dec:.4f}", f"{1000 / dec:.2f}",
                         f"{bw / 1e9:.1f}"])
    path = write_csv("e2e_gpu.csv", ["model", "matmul", "prompt_len", "new_tokens", "prefill_ms", "decode_ms",
                                     "decode_tok_s", "decode_bw_gbs"], rows)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
