"""F9 — Layer-by-layer check of one of our executables against the PyTorch reference dumps.

Owner: Syed Farhan Ali (F9)

For each prompt with a reference in verify/ref/<model>/<prompt>/ (made by dump_reference.py):
  1. run  <exe> --model ... --ids <ref ids> --dump verify/out/<exe-stem>/<model>/<prompt>
  2. compare.py  ref vs ours  (atol = rtol = 1e-3 by default, decision Q10)

Usage:  python verify/check_layers.py --exe build/Release/bin/gpt2_cpu.exe --model small [-v] [--extra ...]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SIZES  # noqa: E402
from compare import compare  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--model", choices=SIZES, default="small")
    ap.add_argument("--prompts", nargs="*", help="subset of prompt names (default: all with a reference)")
    ap.add_argument("--atol", type=float, default=1e-3)
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--ref", type=Path, default=ROOT / "verify" / "ref", help="reference dump root")
    ap.add_argument("--fused", action="store_true",
                    help="fused epilogues: .fc/.attnproj/.fcproj do not exist, so they are skipped (and reported)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args for the exe")
    a = ap.parse_args()

    ref_root = a.ref / a.model
    if not ref_root.exists():
        sys.exit(f"no reference dumps in {ref_root}; run verify/dump_reference.py --model {a.model} --all")
    names = a.prompts or sorted(p.name for p in ref_root.iterdir() if (p / "manifest.txt").exists())
    ok_all = True
    for name in names:
        ref_dir = ref_root / name
        ids = (ref_dir / "ids.txt").read_text().strip()
        out_dir = ROOT / "verify" / "out" / a.exe.stem / a.model / name
        cmd = [str(a.exe), "--model", str(ROOT / "models" / "bin" / f"gpt2-{a.model}.bin"), "--ids", ids,
               "--dump", str(out_dir), *a.extra]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if res.returncode != 0:
            print(f"[{name}] exe failed: {res.stderr.strip()}")
            ok_all = False
            continue
        print(f"--- {a.model}/{name} ({len(ids.split(','))} tokens)")
        ok_all &= compare(ref_dir, out_dir, a.atol, a.rtol, a.verbose,
                          skip=(".fc", ".attnproj", ".fcproj") if a.fused else ())
    print("ALL PASS" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
