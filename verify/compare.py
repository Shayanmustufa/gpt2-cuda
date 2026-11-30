"""F9 — Compare two tensor-dump directories (ours vs PyTorch reference) tensor by tensor.

Owner: Syed Farhan Ali (F9)

Pass criterion per element (decision Q10, amended 2026-11-19 as decision D7):
    |ours - ref| <= atol + rtol * |ref| + stol * max|ref_tensor|      (defaults 1e-3, 1e-3, 1e-5)
The stol term is "scale-aware": an output that is the sum of many large terms that cancel (e.g. a value of
-0.04 built from 4096 terms with sum|terms| = 446) inherits error proportional to the size of the terms, not of
the result, so a purely element-relative bound mis-flags it. 1e-5 x the tensor's largest value is still ~5
significant digits relative to the tensor's scale.
Reported per tensor: max abs error, max relative error (vs max |ref|), and the worst ratio
  err / allowance  — a tensor passes when this is <= 1.
For logits we also report how many positions agree on the argmax (top-1 token).

Usage:  python verify/compare.py REF_DIR OURS_DIR [--atol 1e-3] [--rtol 1e-3] [--stol 1e-5] [--verbose]
Exit code 0 = all tensors pass.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_tensor_dir  # noqa: E402

DEFAULT_ATOL, DEFAULT_RTOL, DEFAULT_STOL = 1e-3, 1e-3, 1e-5


def compare(ref_dir: Path, ours_dir: Path, atol: float = DEFAULT_ATOL, rtol: float = DEFAULT_RTOL,
            verbose: bool = False, stol: float = DEFAULT_STOL, skip: tuple[str, ...] = ()) -> bool:
    ref = read_tensor_dir(ref_dir)
    ours = read_tensor_dir(ours_dir)
    # `skip`: suffixes of tensors a fused kernel never materializes (e.g. .fc); always reported, never silent
    skipped = [n for n in ref if skip and n not in ours and n.endswith(skip)]
    missing = [n for n in ref if n not in ours and n not in skipped]
    if skipped:
        print(f"skipped {len(skipped)} tensors not materialized by fused kernels (*{', *'.join(skip)})")
    if missing:
        print(f"MISSING in ours: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    n_pass = n_fail = 0
    worst = ("", 0.0)
    rows = []
    for name, r in ref.items():
        if name not in ours:
            continue
        o = ours[name]
        if o.shape != r.shape:
            print(f"SHAPE MISMATCH {name}: ref {r.shape} ours {o.shape}")
            n_fail += 1
            continue
        r64, o64 = r.astype(np.float64), o.astype(np.float64)
        err = np.abs(o64 - r64)
        scale = float(np.abs(r64).max())
        ratio = float(np.max(err / (atol + rtol * np.abs(r64) + stol * scale)))
        max_abs = float(err.max())
        rel = max_abs / max(scale, 1e-30)
        ok = ratio <= 1.0 and bool(np.all(np.isfinite(o)))
        n_pass += ok
        n_fail += not ok
        if ratio > worst[1]:
            worst = (name, ratio)
        rows.append((name, max_abs, rel, ratio, ok))

    if verbose:
        print(f"{'tensor':<14} {'max_abs_err':>12} {'rel_to_max':>11} {'ratio':>8}")
        for name, max_abs, rel, ratio, ok in rows:
            print(f"{name:<14} {max_abs:12.3e} {rel:11.3e} {ratio:8.3f} {'' if ok else 'FAIL'}")
    else:
        for name, max_abs, rel, ratio, ok in rows:
            if not ok:
                print(f"FAIL {name}: max_abs {max_abs:.3e}, ratio {ratio:.2f}")

    summary = {n: (a, rr) for n, a, rr, _, _ in rows}
    if "logits" in ref and "logits" in ours:
        top1_ref = ref["logits"].argmax(-1)
        top1_ours = ours["logits"].argmax(-1)
        agree = int((top1_ref == top1_ours).sum())
        print(f"logits: max_abs_err {summary['logits'][0]:.3e} | top-1 agreement {agree}/{len(top1_ref)} positions")
    block_outs = [n for n in summary if n.endswith(".out")]
    if block_outs:
        last = block_outs[-1]
        print(f"last block output ({last}): max_abs_err {summary[last][0]:.3e}")
    print(f"{n_pass}/{n_pass + n_fail} tensors within atol={atol:g}, rtol={rtol:g}, stol={stol:g} | "
          f"worst: {worst[0]} (ratio {worst[1]:.3f}) -> {'PASS' if n_fail == 0 and not missing else 'FAIL'}")
    return n_fail == 0 and not missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("ours", type=Path)
    ap.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    ap.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    ap.add_argument("--stol", type=float, default=DEFAULT_STOL)
    ap.add_argument("--verbose", "-v", action="store_true")
    a = ap.parse_args()
    sys.exit(0 if compare(a.ref, a.ours, a.atol, a.rtol, a.verbose, a.stol) else 1)


if __name__ == "__main__":
    main()
