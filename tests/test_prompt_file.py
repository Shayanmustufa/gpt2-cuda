"""--prompt-file: a UTF-8 byte-order mark and ONE final line break are not part of the prompt; anything else is.

Usage:  .venv\\Scripts\\python.exe tests\\test_prompt_file.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = b"Hello, my name is"  # 5 tokens
CASES = {"plain": (TEXT, 5), "BOM": (b"\xef\xbb\xbf" + TEXT, 5), "BOM + CRLF": (b"\xef\xbb\xbf" + TEXT + b"\r\n", 5),
         "LF": (TEXT + b"\n", 5), "two LF (one is kept)": (TEXT + b"\n\n", 6)}
bad = 0
with tempfile.TemporaryDirectory() as d:
    for name, (data, want) in CASES.items():
        p = Path(d) / "p.txt"
        p.write_bytes(data)
        out = subprocess.run([str(ROOT / "build/Release/bin/gpt2.exe"), "--prompt-file", str(p), "--max-new", "1", "--greedy",
                              "--json", "--quiet"], capture_output=True, text=True, cwd=ROOT)
        got = json.loads(out.stdout.strip().splitlines()[-1])["prompt_len"] if out.returncode == 0 else out.stderr
        bad += got != want
        print(f"{name:22s} {got} tokens (expected {want}) {'ok' if got == want else 'FAIL'}")
print("FAIL" if bad else "PASS")
sys.exit(bool(bad))
