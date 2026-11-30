"""F8/F10 — OpenMP thread scaling of the CPU baseline.

Owner: Shayan Mustafa (F8)

Runs gpt2_cpu_omp.exe with 1..28 threads (and the serial gpt2_cpu.exe as the reference) on the 253-token
'long' prompt, generating 32 greedy tokens. Reports prefill and decode throughput, speedup vs the serial
build, and parallel efficiency. The i7-14700 has 8 P-cores (16 threads with HT) + 12 E-cores, so scaling
past 8 threads mixes fast and slow cores.

Usage:  python bench/omp_scaling.py [--model small] [--reps 3]
Output: bench/results/omp_scaling_<model>.csv + a Markdown table on stdout.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import decode_ms, long_prompt_ids, run_json, write_csv  # noqa: E402

THREADS = [1, 2, 4, 6, 8, 12, 16, 20, 24, 28]


def best_of(exe: str, args: list[str], reps: int) -> tuple[float, float]:
    """(prefill_ms, decode_ms) — best of `reps` runs (least OS interference)."""
    runs = [run_json(exe, args) for _ in range(reps)]
    return min(r["prefill_ms"] for r in runs), min(decode_ms(r) for r in runs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=32)
    a = ap.parse_args()
    ids = long_prompt_ids()
    base = ["--model", a.model, "--ids", ",".join(map(str, ids)), "--max-new", str(a.max_new), "--greedy",
            "--ignore-eot"]

    s_pre, s_dec = best_of("gpt2_cpu.exe", base, a.reps)
    rows = [["serial", "", f"{s_pre:.1f}", f"{len(ids) * 1000 / s_pre:.1f}", f"{s_dec:.2f}", f"{1000 / s_dec:.2f}",
             "1.00", "1.00", ""]]
    print(f"\n### OpenMP scaling — GPT-2 {a.model}, prompt {len(ids)} tok, {a.max_new} greedy tokens (best of {a.reps})\n")
    print("| Threads | Prefill ms | Prefill tok/s | Decode ms/tok | Decode tok/s | Prefill speedup | Decode speedup | Decode efficiency |")
    print("|---|---|---|---|---|---|---|---|")
    print(f"| serial exe | {s_pre:.0f} | {len(ids) * 1000 / s_pre:.0f} | {s_dec:.2f} | {1000 / s_dec:.1f} | 1.00x | 1.00x | — |")
    for t in THREADS:
        pre, dec = best_of("gpt2_cpu_omp.exe", base + ["--threads", str(t)], a.reps)
        sp_pre, sp_dec = s_pre / pre, s_dec / dec
        print(f"| {t} | {pre:.0f} | {len(ids) * 1000 / pre:.0f} | {dec:.2f} | {1000 / dec:.1f} | {sp_pre:.2f}x | "
              f"{sp_dec:.2f}x | {100 * sp_dec / t:.0f}% |", flush=True)
        rows.append(["omp", t, f"{pre:.1f}", f"{len(ids) * 1000 / pre:.1f}", f"{dec:.2f}", f"{1000 / dec:.2f}",
                     f"{sp_pre:.2f}", f"{sp_dec:.2f}", f"{sp_dec / t:.3f}"])
    path = write_csv(f"omp_scaling_{a.model}.csv",
                     ["build", "threads", "prefill_ms", "prefill_tok_s", "decode_ms", "decode_tok_s",
                      "prefill_speedup", "decode_speedup", "decode_efficiency"], rows)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
