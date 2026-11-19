"""F2/F9 — Generate tokenizer test cases with tiktoken as ground truth.

Owner: Syed Farhan Ali (F2, F9)

Writes tests/data/tokenizer_cases.bin, read by test_tokenizer.exe:
  magic "TKC1" (int32), n_cases (int32), then per case:
    uint32 text_len, text bytes (UTF-8), uint32 n_ids, int32 ids[n_ids] (tiktoken gpt2 encode_ordinary)

Corpus = hand-written edge cases + multilingual text + seeded random fuzz strings + real files
(our docs and some Python stdlib sources). Python's str.isspace() differs from tiktoken's \\s, so the fuzz
alphabet deliberately includes those corner characters.

Usage:  .venv\\Scripts\\python.exe tools\\gen_tokenizer_cases.py
"""
from __future__ import annotations

import random
import struct
import sys
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "data" / "tokenizer_cases.bin"

EDGE_CASES = [
    "", " ", "  ", "\n", "\n\n", " \n", "\n ", "a", "Hello world", "Hello  world", "Hello   world ",
    "Hello world!", "  leading spaces", "trailing spaces   ", "tabs\tand\ttabs", "\t\tindent", "line1\nline2",
    "line1\r\nline2", "a\n\n\nb", "x \n y", "end with newline\n",
    "I'm you're we've they'll he'd she's it's don't", "I'M YOU'RE", "'s 't 're 've 'm 'll 'd", "''s", "'''",
    " 's", "can't won't shan't", "rock'n'roll", "it's 'quoted'",
    "12345", "3.14159", "1,000,000", "abc123def", " 42", "  42", "100%", "$5.99", "2026-11-17", "v1.2.3",
    "!!!", "...", "?!", "a!b", "hello,world", "(parens)", "[brackets]", "{braces}", "<|endoftext|>",
    "foo<|endoftext|>bar", "email@example.com", "https://example.com/path?q=1&r=2", "C:\\Users\\x",
    "café", "naïve", "Straße", "Ελληνικά", "Русский текст", "中文测试", "日本語のテキスト", "한국어",
    "العربية", "עברית", "हिन्दी", "ภาษาไทย", "Tiếng Việt", "e\u0301", "a\u0300\u0301b",
    "emoji 👍 test", "👨‍👩‍👧‍👦", "🇵🇰 flag", "😀😃😄", "mixed中文and English", "١٢٣ arabic digits", "½ ¾ ⅓",
    "Ⅻ roman", "²³ superscripts", "\u00a0nbsp\u00a0", "\u3000ideographic\u3000space", "\u2028line sep",
    "\u0085next line", "\u000b\u000c vt ff", "\x1c\x1d\x1e\x1f info seps", "\x00null\x7fdel", "zero\u200bwidth",
    "BOM\ufeffhere", "    def f(x):\n        return x  # comment\n", "a  \n  b", "word \t word", " \t \n ",
]

FUZZ_PIECES = [
    "a", "b", "Z", "hello", "World", "x", "0", "7", "42", "9999", " ", " ", " ", "  ", "   ", "\n", "\n\n",
    "\t", "\r\n", "'", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'LL", "!", ".", ",", "?", "-",
    "--", "...", "(", ")", "\"", "#", "@", "_", "é", "ß", "Ж", "中", "語", "ا", "ע", "क", "ि", "\u0301",
    "👍", "🙂", "\u200d", "\ufe0f", "٣", "½", "Ⅻ", "²", "\u00a0", "\u3000", "\u2028", "\u0085", "\x0b",
    "\x0c", "\x1c", "\x1f", "\x00", "\x7f", "\u200b", "<|endoftext|>",
]


def fuzz_cases(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        k = rng.randint(1, 40)
        out.append("".join(rng.choice(FUZZ_PIECES) for _ in range(k)))
    return out


def file_cases() -> list[str]:
    files = sorted((ROOT / "docs").glob("*.md"))
    stdlib = Path(sys.base_prefix) / "Lib"
    files += [stdlib / name for name in ("textwrap.py", "this.py", "difflib.py", "json/encoder.py")]
    texts = []
    for p in files:
        if p.exists():
            texts.append(p.read_text(encoding="utf-8", errors="replace"))
    return texts


def main() -> None:
    enc = tiktoken.get_encoding("gpt2")
    cases = EDGE_CASES + fuzz_cases(5000, seed=1234) + file_cases()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_tokens = 0
    with open(OUT, "wb") as f:
        f.write(struct.pack("<ii", struct.unpack("<i", b"TKC1")[0], len(cases)))
        for text in cases:
            data = text.encode("utf-8")
            ids = enc.encode_ordinary(text)
            n_tokens += len(ids)
            f.write(struct.pack("<I", len(data)))
            f.write(data)
            f.write(struct.pack("<I", len(ids)))
            f.write(struct.pack(f"<{len(ids)}i", *ids))
    print(f"{OUT}: {len(cases)} cases, {n_tokens:,} tokens (tiktoken {tiktoken.__version__})")


if __name__ == "__main__":
    main()
