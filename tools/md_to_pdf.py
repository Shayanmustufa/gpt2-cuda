"""Convert a Markdown document to a print-ready A4 PDF (Markdown -> HTML -> headless Microsoft Edge).

Usage:  .venv\\Scripts\\python.exe tools\\md_to_pdf.py docs\\08-learn-the-project.md [out.pdf]
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm;
        @bottom-right { content: counter(page) " / " counter(pages); font: 8.5pt "Segoe UI"; color: #666; }
        @bottom-left { content: "GPT-2 in CUDA C++ - project guide"; font: 8.5pt "Segoe UI"; color: #666; } }
* { box-sizing: border-box; }
body { font: 10pt/1.48 "Segoe UI", Arial, sans-serif; color: #1b1b1b; margin: 0; -webkit-print-color-adjust: exact; }
h1 { font-size: 20pt; margin: 0 0 8pt; line-height: 1.2; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 1.2pt solid #257de0; break-after: avoid; }
h3 { font-size: 11.2pt; margin: 12pt 0 4pt; color: #174f91; break-after: avoid; }
p, li { margin: 4pt 0; orphans: 3; widows: 3; }
ul, ol { padding-left: 17pt; margin: 4pt 0; }
hr { display: none; }
code { font: 8.6pt Consolas, monospace; background: #eef1f5; padding: 0 2pt; border-radius: 2pt; overflow-wrap: anywhere; }
pre { background: #f4f6f9; border-left: 2.5pt solid #257de0; padding: 6pt 8pt; margin: 6pt 0; break-inside: avoid; white-space: pre-wrap;
      overflow-wrap: anywhere; }
pre code { background: none; padding: 0; font-size: 7.2pt; line-height: 1.4; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt; font-size: 9pt; break-inside: avoid; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #e6eef9; text-align: left; }
th, td { border: 0.6pt solid #c9d2de; padding: 3pt 5pt; vertical-align: top; overflow-wrap: break-word; }
"""


def main() -> None:
    src = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else src.with_suffix(".pdf")
    text = src.read_text(encoding="utf-8")
    title = next((l[2:] for l in text.splitlines() if l.startswith("# ")), src.stem)
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(text)
    html = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "doc.html"
        page.write_text(html, encoding="utf-8")
        out.unlink(missing_ok=True)
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp}\\profile",
                        "--no-pdf-header-footer", f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True, timeout=120)
    if not out.exists():
        sys.exit("Edge did not write the PDF")
    from pypdf import PdfReader
    print(f"{out}: {len(PdfReader(out).pages)} pages, {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
