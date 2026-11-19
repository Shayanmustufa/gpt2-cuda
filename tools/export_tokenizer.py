"""F2 — Export the GPT-2 byte-level BPE tables for the C++ tokenizer.

Owner: Syed Farhan Ali (F2)

Reads models/hf/gpt2-small/{vocab.json, merges.txt} (identical for all GPT-2 sizes) and writes
models/bin/gpt2-tokenizer.bin (docs/05-plan.md §3.2):

  header  8 x int32 : magic "BPE2", version, vocab_size, n_merges, eot_id, 0, 0, 0
  vocab   for id in 0..vocab_size-1 : uint8 length, then the token's RAW BYTES
  merges  n_merges x (int32 left_id, int32 right_id, int32 result_id), in rank order

GPT-2's vocab.json stores tokens through a byte->printable-unicode remapping ("bytes_to_unicode");
we undo it here so the C++ side works purely on bytes.
Verified invariant: merge #i produces token id 256 + i, so a merge's rank == its result id.

Usage:  .venv\\Scripts\\python.exe tools\\export_tokenizer.py
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "hf" / "gpt2-small"
OUT = ROOT / "models" / "bin" / "gpt2-tokenizer.bin"

MAGIC = struct.unpack("<i", b"BPE2")[0]
VERSION = 1
EOT_TEXT = "<|endoftext|>"


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte <-> unicode-char mapping (printable bytes map to themselves)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def main() -> None:
    vocab: dict[str, int] = json.loads((SRC / "vocab.json").read_text(encoding="utf-8"))
    merge_lines = (SRC / "merges.txt").read_text(encoding="utf-8").splitlines()
    merges = [m.split(" ") for m in merge_lines if m and not m.startswith("#version")]

    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}
    id_to_bytes: list[bytes] = [b""] * len(vocab)
    for tok, idx in vocab.items():
        id_to_bytes[idx] = EOT_TEXT.encode() if tok == EOT_TEXT else bytes(byte_decoder[ch] for ch in tok)
    assert all(len(b) > 0 for b in id_to_bytes), "gap in vocab ids"
    assert max(len(b) for b in id_to_bytes) <= 255, "token longer than 255 bytes"
    eot_id = vocab[EOT_TEXT]

    # The 256 single-byte tokens must all exist (byte-level BPE can encode any byte sequence).
    single = {b[0] for b in id_to_bytes if len(b) == 1}
    assert single == set(range(256)), "missing single-byte tokens"

    triples = []
    for i, (a, b) in enumerate(merges):
        left, right, result = vocab[a], vocab[b], vocab[a + b]
        assert result == 256 + i, f"merge {i} ({a!r} {b!r}) -> {result}, expected {256 + i}"
        assert id_to_bytes[left] + id_to_bytes[right] == id_to_bytes[result]
        triples.append((left, right, result))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(struct.pack("<8i", MAGIC, VERSION, len(id_to_bytes), len(triples), eot_id, 0, 0, 0))
        for b in id_to_bytes:
            f.write(struct.pack("<B", len(b)))
            f.write(b)
        for t in triples:
            f.write(struct.pack("<3i", *t))
    print(f"{OUT.name}: vocab {len(id_to_bytes)}, merges {len(triples)}, eot {eot_id}, {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
