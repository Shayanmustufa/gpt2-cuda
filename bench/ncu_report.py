"""F10 — Nsight Compute per-kernel hardware report of a real engine run.

Owner: all members (F10)

Profiles gpt2.exe (253-token prompt, 4 new tokens) and aggregates every launch of the real PREFILL and of the LAST DECODE
STEP per kernel: time, DRAM bytes, DRAM throughput (% of the sustained peak), L2 hit rate and SM busy %. The steps run by
GpuModel::warmup() are excluded: each step ends with one argmax/sample launch, so launches are grouped by step.
  --cache-control none: ncu otherwise flushes the caches before every kernel, which makes data the previous kernel just
  wrote look like DRAM traffic. (Multi-pass replay can still warm or perturb the caches, so treat L2/DRAM as indicative.)
  --clock-control none: normal boost clocks. ncu still replays and serializes kernels, so use the RATES and the relative
  time, not the absolute total, as the result.

Usage:  python bench/ncu_report.py --model small [--label default] [--extra --matmul tiled_reg ...]
Output: bench/results/ncu_<model>_<label>.csv + Markdown tables.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import BIN, ROOT, long_prompt_ids, write_csv  # noqa: E402

NCU = r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.0\target\windows-desktop-win7-x64\ncu.exe"
METRICS = {
    "time": "gpu__time_duration.sum",
    "dram_bytes": "dram__bytes.sum",
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_hit": "lts__t_sector_hit_rate.pct",
}
TIME = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3}
BYTE = {"byte": 1.0, "B": 1.0, "Kbyte": 1e3, "KB": 1e3, "Mbyte": 1e6, "MB": 1e6, "Gbyte": 1e9, "GB": 1e9}


def num(s: str) -> float:
    s = s.replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--label", default="default")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()
    ncu = NCU if Path(NCU).exists() else r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.0\ncu.bat"
    cmd = [ncu, "--csv", "--page", "raw", "--print-units", "base", "--clock-control", "none", "--cache-control", "none", "--metrics",
           ",".join(METRICS.values()), str(BIN / "gpt2.exe"), "--model", a.model, "--ids",
           ",".join(map(str, long_prompt_ids())), "--max-new", "4", "--greedy", "--ignore-eot", "--quiet", *a.extra]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=os.environ)
    text = res.stdout
    start = text.find('"ID"')
    if start < 0:
        sys.exit("ncu produced no table:\n" + (text + res.stderr)[-1500:])
    rows = list(csv.reader(io.StringIO(text[start:])))
    head, units = rows[0], rows[1]
    col = {k: head.index(m) for k, m in METRICS.items()}
    name_i = head.index("Kernel Name")
    tscale, bscale = TIME.get(units[col["time"]], None), BYTE.get(units[col["dram_bytes"]], None)
    if tscale is None or bscale is None:
        sys.exit(f"unexpected units: time {units[col['time']]!r}, bytes {units[col['dram_bytes']]!r}")
    steps: list[list[dict]] = [[]]
    for r in rows[2:]:
        if len(r) < len(head):
            continue
        raw = r[name_i]
        steps[-1].append({"name": raw.split("::")[-1].split("(")[0].strip() if "<" not in raw else raw.replace("void ", "").split("(const")[0].split("(float")[0].split("::")[-1],
                          "us": num(r[col["time"]]) * tscale, "bytes": num(r[col["dram_bytes"]]) * bscale,
                          **{k: num(r[col[k]]) for k in ("dram_pct", "sm_pct", "l2_hit")}})
        if "argmax" in raw or "sample_kernel" in raw:
            steps.append([])
    steps = [s for s in steps if s]
    # 3 warm-up steps (T=2, T=1, T=1), then the real prefill, then 3 decode steps
    if len(steps) < 7:
        sys.exit(f"expected >= 7 steps, found {len(steps)}")
    out = []
    for phase, step in (("prefill", steps[3]), ("decode", steps[-1])):
        total = sum(k["us"] for k in step)
        agg: dict[str, list[dict]] = {}
        for k in step:
            agg.setdefault(k["name"], []).append(k)
        print(f"\n#### {a.model} / {a.label} — {phase}: {len(step)} launches, {total / 1e3:.3f} ms kernel time\n")
        print("| Kernel | launches | time us | % | DRAM MB | GB/s | DRAM % of peak | SM % | L2 hit % |\n|---|---|---|---|---|---|---|---|---|")
        for name, ks in sorted(agg.items(), key=lambda kv: -sum(x["us"] for x in kv[1])):
            us, by = sum(x["us"] for x in ks), sum(x["bytes"] for x in ks)
            w = {k: sum(x[k] * x["us"] for x in ks) / us for k in ("dram_pct", "sm_pct", "l2_hit")}  # time-weighted
            row = [a.model, a.label, phase, name, len(ks), f"{us:.1f}", f"{100 * us / total:.1f}", f"{by / 1e6:.2f}",
                   f"{by / 1e3 / us:.0f}", f"{w['dram_pct']:.1f}", f"{w['sm_pct']:.1f}", f"{w['l2_hit']:.1f}"]
            out.append(row)
            if 100 * us / total >= 1.0:
                print("| " + " | ".join(str(x) for x in row[3:]) + " |")
    path = write_csv(f"ncu_{a.model}_{a.label}.csv", ["model", "label", "phase", "kernel", "launches", "time_us", "time_pct",
                     "dram_mb", "dram_gbs", "dram_pct_peak", "sm_pct", "l2_hit_pct"], out)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
