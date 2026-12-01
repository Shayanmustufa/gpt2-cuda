"""F10 — Final benchmark matrix (decisions Q25-Q28).

Owner: all members (F10)

Protocol (Q27): prompt lengths {16, 128, 512}, 128 new greedy tokens, 3 warm-up + 10 timed runs in one process, median and
p90. CPU backends use 1 warm-up + 3 timed runs (a Medium serial run takes ~20 s), recorded in the `timed_runs` column.
A run's decode time = median step of that run; the table reports the median / p90 over runs.
The generated tokens of every configuration are compared with PyTorch eager FP32 for the same prompt (column `same_tokens`),
so a fast-but-wrong configuration cannot enter the table unnoticed.
CPU placement: on this hybrid CPU PyTorch decodes Small at 5.3 ms on P-cores but 11.7 ms on E-cores (Python launch overhead),
depending on where Windows happens to run it; our engine is unaffected (2.07-2.11 ms). Everything is therefore pinned to the
P-cores (logical CPUs 0-15), PyTorch's best case. Only the 28-thread OpenMP run uses all CPUs.
Interference guard: before every configuration the script waits until the GPU draws < 45 W for 3 s (nothing else is using it; idle
is ~12 W at 210 MHz and ~30 W just after a run, a busy GPU draws > 60 W) and checks free commit memory. nvidia-smi's utilization
is NOT used: at idle clocks the desktop alone shows 25-40%. The power seen before the run and the free memory are stored with the row.
After a run, p90/median > 1.10 is flagged in the `noisy` column. Rows are never re-run selectively: repeat a whole group.
Results are appended per (model, backend) to bench/results/final.csv; re-running a configuration replaces its rows.

Usage:  python bench/run_benchmarks.py --models small --groups gpu pytorch cpu
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import BIN, RESULTS, ROOT, long_prompt_ids  # noqa: E402

LENS = [16, 128, 512]
NEW = 128
PEAK_GBS = 302.0  # bandwidthTest device-to-device, 2026-11-17 (291 on driver 596.71); theoretical 360
CFG = {"small": (12, 768), "medium": (24, 1024), "large": (36, 1280), "xl": (48, 1600)}
GROUPS = {
    "pytorch": [("pytorch eager fp32", ["--attn", "eager"]), ("pytorch sdpa fp32", ["--attn", "sdpa"]),
                ("pytorch sdpa fp16", ["--attn", "sdpa", "--dtype", "fp16"])],
    "gpu": [("gpu naive (Phase 5)", ["--matmul", "naive", "--attention", "unfused"]), ("gpu default fp32", []),
            ("gpu fp16", ["--dtype", "fp16"]), ("gpu cublas fp32", ["--matmul", "cublas"])],
    "cpu": [("cpu serial", []), ("cpu openmp 8", ["--threads", "8"]), ("cpu openmp 28", ["--threads", "28"])],
}
HEAD = ["driver", "model", "backend", "prompt_len", "cores", "timed_runs", "prefill_ms", "prefill_p90", "prefill_tok_s", "decode_ms",
        "decode_p90", "decode_tok_s", "decode_gbs", "pct_of_302", "same_tokens", "noisy",
        "gpu_watts_before", "free_commit_gb"]


P_CORES, ALL_CORES = (1 << 16) - 1, (1 << 28) - 1


def pin(mask: int) -> None:
    """Affinity of this process, inherited by the benchmark it starts."""
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not k.SetProcessAffinityMask(k.GetCurrentProcess(), mask):
        raise OSError("SetProcessAffinityMask failed")


NEED_GB = {"small": 2.5, "medium": 4.0, "large": 7.0, "xl": 12.0}  # PyTorch + its load-time copy; ours needs less


def gpu_watts() -> float:
    return float(subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True).stdout.strip())


def free_commit_gb() -> float:
    class M(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                    ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong),
                    ("av", ctypes.c_ulonglong), ("aev", ctypes.c_ulonglong)]
    m = M()
    m.len = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def wait_for_quiet(model: str, timeout_s: int = 300) -> tuple[float, float]:
    free = free_commit_gb()
    if free < NEED_GB[model]:
        raise SystemExit(f"STOP: {free:.1f} GB free commit, {model} needs {NEED_GB[model]} GB. Close WSL/Docker and other programs.")
    quiet, t0, last = 0, time.time(), 0.0
    while quiet < 3:
        last = gpu_watts()
        quiet = quiet + 1 if last < 45 else 0
        if time.time() - t0 > timeout_s:
            raise SystemExit(f"STOP: the GPU stayed busy ({last:.0f} W) for {timeout_s} s; something else is using it.")
        time.sleep(1)
    return last, free


def p90(v: list[float]) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]


def decode_gbytes(model: str, ctx: float, bytes_per: float) -> float:
    """GB one decode step must read: weight matrices + LM head + biases/LN + KV cache at `ctx` positions."""
    L, d = CFG[model]
    mats = L * (3 * d * d + d * d + 4 * d * d + 4 * d * d) + d * 50257
    small = L * (3 * d + d + 4 * d + d + 4 * d) + 2 * d
    return (bytes_per * (mats + 2 * L * ctx * d) + 4 * small) / 1e9


def run(backend: str, extra: list[str], model: str, ids: list[int], warm: int, timed: int) -> tuple[list[dict], list[int]]:
    common = ["--model", model, "--ids", ",".join(map(str, ids)), "--max-new", str(NEW), "--repeat", str(warm + timed)]
    if backend.startswith("pytorch"):
        cmd = [sys.executable, str(ROOT / "bench" / "pytorch_baseline.py"), *common, *extra]
    else:
        exe = "gpt2.exe" if backend.startswith("gpu") else "gpt2_cpu.exe" if backend == "cpu serial" else "gpt2_cpu_omp.exe"
        cmd = [str(BIN / exe), *common, "--greedy", "--ignore-eot", "--json", "--quiet", *extra]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    lines = [json.loads(x) for x in res.stdout.splitlines() if x.startswith("{")]
    if res.returncode or len(lines) != warm + timed:
        raise RuntimeError(f"{backend} {model}: rc {res.returncode}, {len(lines)} results\n{res.stderr[-800:]}")
    return lines[warm:], lines[-1]["tokens"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(CFG))
    ap.add_argument("--groups", nargs="*", default=list(GROUPS))
    ap.add_argument("--lens", nargs="*", type=int, default=LENS)
    ap.add_argument("--resume", action="store_true", help="skip configurations already in final.csv (after an interruption)")
    a = ap.parse_args()
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                            text=True).stdout.strip()
    base = long_prompt_ids()
    path = RESULTS / "final.csv"
    refs_path = RESULTS / "final_reference_tokens.json"
    refs: dict[str, list[int]] = json.loads(refs_path.read_text()) if refs_path.exists() else {}
    print("| Model | Backend | Prompt | Prefill ms (p90) | Decode ms/tok (p90) | Decode tok/s | Decode GB/s | Same tokens as PyTorch |")
    print("|---|---|---|---|---|---|---|---|")
    for model in a.models:
        for plen in a.lens:
            ids = (base * 4)[:plen]
            for g in a.groups:
                for backend, extra in GROUPS[g]:
                    if g == "cpu" and model not in ("small", "medium"):
                        continue  # decision Q26
                    if a.resume and path.exists() and any(
                            x[1:4] == [model, backend, str(plen)] for x in csv.reader(open(path, encoding="utf-8"))):
                        continue
                    warm, timed = (1, 3) if g == "cpu" else (3, 10)
                    cores = "all" if backend == "cpu openmp 28" else "P"
                    pin(ALL_CORES if cores == "all" else P_CORES)
                    busy, free = wait_for_quiet(model)
                    runs, toks = run(backend, extra, model, ids, warm, timed)
                    key = f"{model}/{plen}"
                    if backend == "pytorch eager fp32":
                        refs[key] = toks
                        refs_path.write_text(json.dumps(refs))
                    same = "n/a" if key not in refs else (
                        "yes" if toks == refs[key] else
                        f"differs at {next(i for i, (x, y) in enumerate(zip(toks, refs[key])) if x != y)}")
                    pre = [r["prefill_ms"] for r in runs]
                    dec = [statistics.median(r["step_ms"]) for r in runs]
                    pm, dm = statistics.median(pre), statistics.median(dec)
                    gb = decode_gbytes(model, plen + NEW / 2, 2.0 if "fp16" in backend else 4.0)
                    gbs = gb / (dm / 1e3)
                    row = [driver, model, backend, plen, cores, timed, f"{pm:.4f}", f"{p90(pre):.4f}", f"{plen * 1e3 / pm:.1f}",
                           f"{dm:.4f}", f"{p90(dec):.4f}", f"{1e3 / dm:.2f}", f"{gbs:.1f}", f"{100 * gbs / PEAK_GBS:.1f}", same,
                           "yes" if p90(pre) > 1.1 * pm or p90(dec) > 1.1 * dm else "no", f"{busy:.0f}", f"{free:.1f}"]
                    print(f"| {model} | {backend} | {plen} | {pm:.2f} ({p90(pre):.2f}) | {dm:.3f} ({p90(dec):.3f}) | {1e3 / dm:.1f} | "
                          f"{gbs:.0f} | {same} |", flush=True)
                    old = list(csv.reader(open(path, encoding="utf-8"))) if path.exists() else [HEAD]
                    keep = [r for r in old[1:] if (r[1], r[2], r[3]) != (model, backend, str(plen))]
                    with open(path, "w", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerows([HEAD, *keep, row])
    print(f"saved {path}")


if __name__ == "__main__":
    main()
