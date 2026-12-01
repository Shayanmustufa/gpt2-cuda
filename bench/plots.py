"""F10 — Figures for the report, from bench/results/*.csv (static PNG + PDF, print-friendly light theme).

Owner: all members (F10)

Every figure is drawn only from measured CSV data; a configuration that is missing in the CSV is simply not drawn.
Colors follow the backend (fixed), never its rank. Values are also in the tables of docs/07-results-log.md.

Usage:  python bench/plots.py [--csv bench/results/final.csv] [--out bench/results/figures]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
# One color per backend in EVERY figure: validated palette slots 1-3 for the compared systems, neutral grays for reference
# points (cuBLAS, the old naive kernels) - the next palette hues fail the color-vision check next to blue/orange.
PT, OURS, HALF, CUBLAS, NAIVE = "#257de0", "#f47230", "#00b894", "#555555", "#b8b8b8"
MODELS = ["small", "medium", "large", "xl"]
LABEL = {"small": "Small", "medium": "Medium", "large": "Large", "xl": "XL"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True, "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "ytick.left": False,
                     "legend.frameon": False, "figure.dpi": 150})


def title(fig, main: str, sub: str) -> None:
    fig.text(0.01, 0.985, main, fontsize=12.5, fontweight="bold", va="top", color=INK)
    fig.text(0.01, 0.925, sub, fontsize=9, va="top", color=INK2)


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def grouped(ax, cats, series, fmt="{:.0f}"):
    n, w = len(series), 0.26
    for i, (_, color, vals) in enumerate(series):
        xs = [k + (i - (n - 1) / 2) * w for k in range(len(cats))]
        pts = [(x, v) for x, v in zip(xs, vals) if v is not None]
        bars = ax.bar([p[0] for p in pts], [p[1] for p in pts], w, color=color, edgecolor="white", linewidth=1.5)
        for b in bars:
            ax.annotate(fmt.format(b.get_height()), (b.get_x() + w / 2, b.get_height()), ha="center", va="bottom", fontsize=8,
                        color=INK, xytext=(0, 2), textcoords="offset points",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})  # keeps labels legible over the peak line
    ax.set_xticks(range(len(cats)), cats)
    ax.tick_params(axis="x", length=0)
    ax.figure.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in series], [s for s, _, _ in series],
                     loc="upper right", ncol=len(series), fontsize=9, bbox_to_anchor=(0.995, 0.885))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "bench/results/final.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "bench/results/figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R = list(csv.DictReader(open(a.csv, encoding="utf-8")))

    def get(model, backend, plen, col):
        v = [float(r[col]) for r in R if (r["model"], r["backend"], r["prompt_len"]) == (model, backend, str(plen))]
        return v[0] if v else None

    cats = [LABEL[m] for m in MODELS]
    # 1) generation speed
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    fig.subplots_adjust(top=0.76, left=0.08, right=0.99, bottom=0.09)
    title(fig, "Generation speed", "Tokens per second, 128-token prompt + 128 greedy tokens, median of 10 runs (higher is better)")
    grouped(ax, cats, [("PyTorch FP32 (SDPA)", PT, [get(m, "pytorch sdpa fp32", 128, "decode_tok_s") for m in MODELS]),
                       ("Ours FP32", OURS, [get(m, "gpu default fp32", 128, "decode_tok_s") for m in MODELS]),
                       ("Ours FP16 storage", HALF, [get(m, "gpu fp16", 128, "decode_tok_s") for m in MODELS])])
    ax.set_ylabel("tokens / s")
    save(fig, a.out, "fig1_decode")

    # 2) prefill vs prompt length (small multiples, one axis each)
    fig, axs = plt.subplots(1, 4, figsize=(10.4, 3.6))
    fig.subplots_adjust(top=0.72, left=0.055, right=0.985, bottom=0.14, wspace=0.32)
    title(fig, "Prompt processing speed", "Thousand prompt tokens per second by prompt length, median of 10 runs. Separate scale per model.")
    for ax, m in zip(axs, MODELS):
        for lab, b, c in (("PyTorch FP32 (SDPA)", "pytorch sdpa fp32", PT), ("Ours FP32", "gpu default fp32", OURS),
                          ("Ours + cuBLAS GEMM", "gpu cublas fp32", CUBLAS)):
            pts = [(i, get(m, b, p, "prefill_tok_s")) for i, p in enumerate((16, 128, 512))]
            pts = [(x, y / 1e3) for x, y in pts if y]
            ax.plot([x for x, _ in pts], [y for _, y in pts], color=c, lw=2, marker="s" if c == CUBLAS else "o", ms=7, mec="white",
                    mew=1.5, label=lab,
                    solid_capstyle="round")
        ax.set_xticks(range(3), ["16", "128", "512"])
        ax.set_ylim(0)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.set_xlim(-0.2, 2.2)
        ax.set_title(LABEL[m], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("prompt tokens")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=9, bbox_to_anchor=(0.99, 0.875))
    save(fig, a.out, "fig2_prefill")

    # 3) bandwidth used while generating
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    fig.subplots_adjust(top=0.75, left=0.08, right=0.99, bottom=0.09)
    title(fig, "Memory bandwidth used while generating (FP32)",
          "GB/s = bytes each token must read / step time, 128-token prompt. Line: 302 GB/s measured GPU peak.")
    grouped(ax, cats, [("PyTorch (SDPA)", PT, [get(m, "pytorch sdpa fp32", 128, "decode_gbs") for m in MODELS]),
                       ("Ours, Phase 5 (naive)", NAIVE, [get(m, "gpu naive (Phase 5)", 128, "decode_gbs") for m in MODELS]),
                       ("Ours, default", OURS, [get(m, "gpu default fp32", 128, "decode_gbs") for m in MODELS])])
    ax.axhline(302, color=INK2, lw=1, zorder=0.5)
    ax.set_ylim(0, 350)
    ax.set_ylabel("GB/s")
    save(fig, a.out, "fig3_bandwidth")

    # 4) every backend on Small
    order = ["cpu serial", "cpu openmp 28", "cpu openmp 8", "pytorch eager fp32", "pytorch sdpa fp32", "gpu naive (Phase 5)",
             "gpu cublas fp32", "gpu default fp32", "gpu fp16"]
    names = {"cpu serial": "CPU, 1 thread", "cpu openmp 28": "CPU, 28 threads", "cpu openmp 8": "CPU, 8 threads",
             "pytorch eager fp32": "PyTorch eager", "pytorch sdpa fp32": "PyTorch SDPA", "gpu naive (Phase 5)": "Ours, naive",
             "gpu cublas fp32": "Ours + cuBLAS", "gpu default fp32": "Ours, default", "gpu fp16": "Ours, FP16 storage"}
    pts = [(names[b], get("small", b, 128, "decode_tok_s")) for b in order]
    pts = [p for p in pts if p[1]]
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    fig.subplots_adjust(top=0.82, left=0.2, right=0.95, bottom=0.05)
    title(fig, "All backends, GPT-2 Small, generating", "Tokens per second, 128-token prompt; in brackets: speedup over one CPU thread")
    ax.grid(False)
    ax.barh([p[0] for p in pts], [p[1] for p in pts], 0.6, color=PT)
    base = pts[0][1]
    for i, (_, v) in enumerate(pts):
        ax.annotate(f"{v:.0f}  ({v / base:.1f}x)", (v, i), va="center", fontsize=8.5, xytext=(4, 0), textcoords="offset points")
    ax.set_xlim(0, max(p[1] for p in pts) * 1.15)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    save(fig, a.out, "fig4_all_backends")

    # 5) OpenMP scaling (Phase 6 data)
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True)
    fig.subplots_adjust(top=0.74, left=0.06, right=0.985, bottom=0.14, wspace=0.1)
    title(fig, "OpenMP scaling of the CPU baseline", "Speedup over the serial build (i7-14700: 8 P-cores + 12 E-cores), 253-token prompt, threads not pinned")
    for ax, m in zip(axs, ("small", "medium")):
        S = [r for r in csv.DictReader(open(ROOT / f"bench/results/omp_scaling_{m}.csv", encoding="utf-8")) if r["threads"]]
        x = [int(r["threads"]) for r in S]
        ax.plot(x, [float(r["prefill_speedup"]) for r in S], color=PT, lw=2, marker="o", ms=6, mec="white", label="Prompt processing")
        ax.plot(x, [float(r["decode_speedup"]) for r in S], color=OURS, lw=2, marker="o", ms=6, mec="white", label="Generating")
        ax.set_title(LABEL[m], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("threads")
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28])
        ax.set_ylim(0)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(0.99, 0.875))
    save(fig, a.out, "fig5_openmp")

    # 6) what each Phase 7 step bought
    A = list(csv.DictReader(open(ROOT / "bench/results/ablation_phase7.csv", encoding="utf-8")))
    steps = ["Phase 6 (unfused)", "+ fused attention", "+ fused epilogues", "+ K-sliced GEMM (default)"]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8))
    fig.subplots_adjust(top=0.78, left=0.17, right=0.98, bottom=0.06, wspace=0.12)
    title(fig, "What each Phase 7 optimization gained, GPT-2 Small", "253-token prompt, median of 5 interleaved runs (lower is better)")
    for ax, col, lab in ((axs[0], "prefill_ms", "Prompt processing, ms"), (axs[1], "decode_ms", "Generating, ms per token")):
        v = [float(next(r[col] for r in A if r["model"] == "small" and r["variant"] == s)) for s in steps]
        names6 = ["Phase 6", "+ fused attention", "+ fused epilogues", "+ K-sliced GEMM"]
        ax.grid(False)
        ax.barh(names6[::-1], v[::-1], 0.6, color=PT)
        for i, x in enumerate(v[::-1]):
            ax.annotate(f"{x:.2f}", (x, i), va="center", fontsize=8.5, xytext=(4, 0), textcoords="offset points")
        ax.set_title(lab, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, max(v) * 1.15)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        if ax is axs[1]:
            ax.set_yticklabels([])
    save(fig, a.out, "fig6_ablation")


if __name__ == "__main__":
    main()
