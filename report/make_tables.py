"""Generates report/generated/*.tex from bench/results/*.csv so every measured number in the report comes from data.

Usage:  .venv\\Scripts\\python.exe report\\make_tables.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "generated"
OUT.mkdir(exist_ok=True)
F = float
MODELS, LENS = ("small", "medium", "large", "xl"), ("16", "128", "512")
NAME = {"small": "Small", "medium": "Medium", "large": "Large", "xl": "XL"}
BACK = [("cpu serial", "CPU, 1 thread"), ("cpu openmp 8", "CPU, OpenMP 8 thr."), ("cpu openmp 28", "CPU, OpenMP 28 thr."),
        ("pytorch eager fp32", "PyTorch eager FP32"), ("pytorch sdpa fp32", "PyTorch SDPA FP32"), ("pytorch sdpa fp16", "PyTorch SDPA FP16"),
        ("gpu naive (Phase 5)", "Ours, naive kernels"), ("gpu cublas fp32", "Ours with cuBLAS"), ("gpu default fp32", "\\textbf{Ours, default FP32}"),
        ("gpu fp16", "\\textbf{Ours, FP16 storage}")]
R = list(csv.DictReader(open(ROOT / "bench/results/final.csv", encoding="utf-8")))
assert len(R) == 102


def get(m, b, p):
    return next((r for r in R if (r["model"], r["backend"], r["prompt_len"]) == (m, b, p)), None)


def num(x):
    return f"{x:,.0f}".replace(",", "{,}") if x >= 100 else f"{x:.1f}"


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


for col, p90, med, fn in (("decode_tok_s", "decode_p90", "decode_ms", "decode.tex"), ("prefill_tok_s", "prefill_p90", "prefill_ms", "prefill.tex")):
    L = ["\\begin{tabular}{l" + "rrr" * 4 + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{NAME[m]}}}" for m in MODELS) + " \\\\",
         "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4)), "Prompt tokens & " + " & ".join(list(LENS) * 4) + " \\\\", "\\midrule"]
    for b, label in BACK:
        cells = []
        for m in MODELS:
            for p in LENS:
                r = get(m, b, p)
                cells.append("--" if r is None else num(F(r[col])) + ("$^*$" if F(r[p90]) > 1.1 * F(r[med]) else ""))
        L.append(f"{label} & " + " & ".join(cells) + " \\\\")
        if b in ("cpu openmp 28", "pytorch sdpa fp16"):
            L.append("\\midrule")
    write(fn, L + ["\\bottomrule", "\\end{tabular}"])

L = ["\\begin{tabular}{lcccc}", "\\toprule", " & \\multicolumn{2}{c}{Generation: ours / PyTorch} & \\multicolumn{2}{c}{Prefill, 512 tokens: PyTorch / ours} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Model & FP32 (16 / 128 / 512) & FP16 (16 / 128 / 512) & FP32 & FP16 \\\\", "\\midrule"]
for m in MODELS:
    d = [F(get(m, "gpu default fp32", p)["decode_tok_s"]) / max(F(get(m, f"pytorch {x} fp32", p)["decode_tok_s"]) for x in ("eager", "sdpa")) for p in LENS]
    h = [F(get(m, "gpu fp16", p)["decode_tok_s"]) / F(get(m, "pytorch sdpa fp16", p)["decode_tok_s"]) for p in LENS]
    pf = [F(get(m, f"pytorch sdpa {x}", "512")["prefill_tok_s"]) / F(get(m, y, "512")["prefill_tok_s"]) for x, y in (("fp32", "gpu default fp32"), ("fp16", "gpu fp16"))]
    L.append(f"{NAME[m]} & " + " / ".join(f"{x:.2f}" for x in d) + " & " + " / ".join(f"{x:.2f}" for x in h) + f" & {pf[0]:.2f} & {pf[1]:.2f} \\\\")
write("compare.tex", L + ["\\bottomrule", "\\end{tabular}"])

A = list(csv.DictReader(open(ROOT / "bench/results/ablation_phase7.csv", encoding="utf-8")))
H = list(csv.DictReader(open(ROOT / "bench/results/fp16_phase7.csv", encoding="utf-8")))
STEPS = [("Phase 6 (unfused)", "Phase 6: register-tiled GEMM, split-K GEMV"), ("+ fused attention", "+ fused attention"),
         ("+ fused epilogues", "+ fused bias/GELU/residual"), ("+ K-sliced GEMM (default)", "+ K-sliced $8\\times8$ GEMM (default)")]
L = ["\\begin{tabular}{l" + "rr" * 4 + "}", "\\toprule", " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{NAME[m]}}}" for m in MODELS) + " \\\\",
     "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)), "ms & " + " & ".join(["prefill & step"] * 4) + " \\\\", "\\midrule"]
for k, label in STEPS:
    c = []
    for m in MODELS:
        r = next(x for x in A if x["model"] == m and x["variant"] == k)
        c += [f"{F(r['prefill_ms']):.1f}", f"{F(r['decode_ms']):.2f}"]
    L.append(f"{label} & " + " & ".join(c) + " \\\\")
write("ablation.tex", L + ["\\bottomrule", "\\end{tabular}"])

L = ["\\begin{tabular}{lrrrr}", "\\toprule", "Generation, tok/s & " + " & ".join(NAME[m] for m in MODELS) + " \\\\", "\\midrule"]
for v, label in (("FP32 default", "FP32"), ("FP16 weights only", "FP16 weights"), ("FP16 weights + KV", "FP16 weights + KV cache")):
    L.append(f"{label} & " + " & ".join(f"{1000 / F(next(x for x in H if x['model'] == m and x['variant'] == v)['decode_ms']):.0f}" for m in MODELS) + " \\\\")
write("fp16.tex", L + ["\\bottomrule", "\\end{tabular}"])

L = ["\\begin{tabular}{lrrrr}", "\\toprule", "Kernel (one decode step) & launches & time (\\textmu s) & share & DRAM use \\\\", "\\midrule"]
for label, fn in (("Phase 6 configuration", "ncu_small_phase6.csv"), ("Final FP32 configuration", "ncu_small_default.csv")):
    N = [r for r in csv.DictReader(open(ROOT / "bench/results" / fn, encoding="utf-8")) if r["phase"] == "decode" and F(r["time_pct"]) >= 3.0]
    L.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{label}}}}} \\\\")
    for r in N:
        k = r["kernel"].split("<")[0].replace("_kernel", "")
        k += " (layers)" if r["kernel"].endswith("<4>") else " (LM head)" if r["kernel"].startswith("gemv_splitk_kernel<1>") else ""
        L.append("\\quad " + k.replace("_", "\\_") + f" & {r['launches']} & {F(r['time_us']):.0f} & {F(r['time_pct']):.1f}\\% & {F(r['dram_pct_peak']):.0f}\\% \\\\")
    L.append("\\addlinespace")
write("ncu.tex", L + ["\\bottomrule", "\\end{tabular}"])

noisy = [r for r in R if r["noisy"] == "yes"]
g = lambda m, b, p="128", c="decode_tok_s": F(get(m, b, p)[c])  # noqa: E731
macros = {
    "SmallTok": f"{g('small', 'gpu default fp32'):.0f}", "SmallTokHalf": f"{g('small', 'gpu fp16'):.0f}", "SmallTorch": f"{g('small', 'pytorch sdpa fp32'):.0f}",
    "SmallCpu": f"{g('small', 'cpu serial'):.0f}", "SpeedCpu": f"{g('small', 'gpu default fp32') / g('small', 'cpu serial'):.1f}",
    "SpeedCpuHalf": f"{g('small', 'gpu fp16') / g('small', 'cpu serial'):.1f}", "XlTok": f"{g('xl', 'gpu default fp32'):.0f}", "XlTokHalf": f"{g('xl', 'gpu fp16'):.0f}",
    "BwSmall": f"{g('small', 'gpu default fp32', c='decode_gbs'):.0f}", "BwXl": f"{g('xl', 'gpu default fp32', c='decode_gbs'):.0f}",
    "BwPctSmall": f"{g('small', 'gpu default fp32', c='pct_of_302'):.0f}", "BwPctXl": f"{g('xl', 'gpu default fp32', c='pct_of_302'):.0f}",
    "NoisyAll": str(len(noisy)), **{f"Noisy{k}": str(sum(r["backend"].startswith(v) for r in noisy)) for k, v in (("Gpu", "gpu"), ("Torch", "pytorch"), ("Cpu", "cpu"))},
    "LargeShort": f"{g('large', 'gpu default fp32', '16', 'prefill_tok_s'):.0f}", "LargeShortNaive": f"{g('large', 'gpu naive (Phase 5)', '16', 'prefill_tok_s'):.0f}",
    "XlShort": f"{g('xl', 'gpu default fp32', '16', 'prefill_tok_s'):.0f}", "XlShortNaive": f"{g('xl', 'gpu naive (Phase 5)', '16', 'prefill_tok_s'):.0f}",
}
write("macros.tex", [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()])
print("generated", sorted(p.name for p in OUT.glob("*.tex")))
