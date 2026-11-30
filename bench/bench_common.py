"""Shared helpers for benchmark scripts (F10).

Owner: all members (F10)
"""
from __future__ import annotations

import csv
import importlib.util
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "Release" / "bin"
RESULTS = ROOT / "bench" / "results"

# verify/common.py (prompts + tiktoken ids), loaded under a distinct module name
_spec = importlib.util.spec_from_file_location("verify_common", ROOT / "verify" / "common.py")
verify_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify_common)


def long_prompt_ids() -> list[int]:
    """The 253-token 'long' prompt from verify/prompts.json."""
    text = next(p["text"] for p in verify_common.load_prompts() if p["name"] == "long")
    return verify_common.prompt_ids(text)


def run_json(exe: str, args: list[str]) -> dict:
    """Runs one of our executables with --json --quiet and returns the parsed result line."""
    cmd = [str(BIN / exe), *args, "--json", "--quiet"]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"{exe} {' '.join(args)} failed: {res.stderr.strip()}")
    return json.loads([l for l in res.stdout.splitlines() if l.startswith("{")][-1])


def decode_ms(result: dict) -> float:
    """Median decode step time (robust to occasional OS hiccups)."""
    return statistics.median(result["step_ms"]) if result["step_ms"] else float("nan")


def write_csv(name: str, header: list[str], rows: list[list]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path
