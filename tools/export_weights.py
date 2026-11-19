"""F1 — Export Hugging Face GPT-2 weights to our binary format.

Owner: Syed Farhan Ali (F1)

Output (per model size), in models/bin/:
  gpt2-<size>.bin            header (256 x int32) + all FP32 tensors in a fixed order (docs/05-plan.md §3.1)
  gpt2-<size>.config.txt     human-readable config
  gpt2-<size>.checksums.txt  per-tensor checksums, used by the C++ loader test (inspect_weights.exe)

Weights keep HF's Conv1D [in, out] layout (decision D1). The `h.*.attn.bias` tensors in the checkpoint
are the causal-mask buffer, not parameters, so they are skipped. The LM head is tied to wte (no extra tensor).

Usage:  .venv\\Scripts\\python.exe tools\\export_weights.py [small medium large xl]
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
HF_DIR = ROOT / "models" / "hf"
OUT_DIR = ROOT / "models" / "bin"

MAGIC = 0x47505432  # "2TPG" little-endian bytes -> reads as "GPT2" when printed as int
VERSION = 1
HEADER_INTS = 256
DTYPE_FP32 = 0

# (our name, HF key suffix, shape builder) in FILE ORDER. Must match src/loader/weights.cpp::param_layout().
LAYER_TENSORS = [
    ("ln1_w", "ln_1.weight", lambda d: (d,)),
    ("ln1_b", "ln_1.bias", lambda d: (d,)),
    ("attn_w", "attn.c_attn.weight", lambda d: (d, 3 * d)),
    ("attn_b", "attn.c_attn.bias", lambda d: (3 * d,)),
    ("attnproj_w", "attn.c_proj.weight", lambda d: (d, d)),
    ("attnproj_b", "attn.c_proj.bias", lambda d: (d,)),
    ("ln2_w", "ln_2.weight", lambda d: (d,)),
    ("ln2_b", "ln_2.bias", lambda d: (d,)),
    ("fc_w", "mlp.c_fc.weight", lambda d: (d, 4 * d)),
    ("fc_b", "mlp.c_fc.bias", lambda d: (4 * d,)),
    ("fcproj_w", "mlp.c_proj.weight", lambda d: (4 * d, d)),
    ("fcproj_b", "mlp.c_proj.bias", lambda d: (d,)),
]


def tensor_plan(cfg: dict) -> list[tuple[str, str, tuple[int, ...]]]:
    """Ordered list of (our name, HF key, expected shape)."""
    d, L, V, C = cfg["n_embd"], cfg["n_layer"], cfg["vocab_size"], cfg["n_positions"]
    plan = [("wte", "wte.weight", (V, d)), ("wpe", "wpe.weight", (C, d))]
    for i in range(L):
        for name, suffix, shape in LAYER_TENSORS:
            plan.append((f"h{i}.{name}", f"h.{i}.{suffix}", shape(d)))
    plan += [("lnf_w", "ln_f.weight", (d,)), ("lnf_b", "ln_f.bias", (d,))]
    return plan


def f32_bits(x: np.float32) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', float(x)))[0]:08x}"


def export(size: str) -> None:
    src = HF_DIR / f"gpt2-{size}"
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    assert cfg.get("activation_function") == "gelu_new", cfg.get("activation_function")
    assert abs(cfg.get("layer_norm_epsilon", 1e-5) - 1e-5) < 1e-12
    assert cfg["n_embd"] % cfg["n_head"] == 0
    plan = tensor_plan(cfg)
    total = sum(int(np.prod(s)) for _, _, s in plan)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_bin = OUT_DIR / f"gpt2-{size}.bin"
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[:8] = [MAGIC, VERSION, cfg["n_layer"], cfg["n_head"], cfg["n_embd"],
                  cfg["n_positions"], cfg["vocab_size"], DTYPE_FP32]
    lo = total & 0xFFFFFFFF
    header[8] = lo - (1 << 32) if lo >= (1 << 31) else lo  # low 32 bits, stored as int32 bit pattern
    header[9] = total >> 32
    header[10] = np.array([cfg.get("layer_norm_epsilon", 1e-5)], dtype=np.float32).view(np.int32)[0]

    checksum_lines = ["# name numel sum_f64 abs_sum_f64 first_bits last_bits"]
    with safe_open(src / "model.safetensors", framework="numpy") as f:
        keys = set(f.keys())
        prefix = "transformer." if "transformer.wte.weight" in keys else ""
        with open(out_bin, "wb") as out:
            out.write(header.tobytes())
            for name, key, shape in plan:
                t = f.get_tensor(prefix + key)
                if t.dtype != np.float32:
                    raise TypeError(f"{key}: expected float32, got {t.dtype}")
                if tuple(t.shape) != shape:
                    raise ValueError(f"{key}: expected shape {shape}, got {t.shape}")
                t = np.ascontiguousarray(t, dtype="<f4")
                out.write(t.tobytes())
                flat = t.reshape(-1)
                checksum_lines.append(
                    f"{name} {flat.size} {float(np.sum(flat, dtype=np.float64)):.17g} "
                    f"{float(np.sum(np.abs(flat), dtype=np.float64)):.17g} "
                    f"{f32_bits(flat[0])} {f32_bits(flat[-1])}")

    expected_bytes = HEADER_INTS * 4 + total * 4
    actual = out_bin.stat().st_size
    assert actual == expected_bytes, (actual, expected_bytes)

    (OUT_DIR / f"gpt2-{size}.checksums.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    (OUT_DIR / f"gpt2-{size}.config.txt").write_text(
        f"model        gpt2-{size}\n"
        f"n_layer      {cfg['n_layer']}\n"
        f"n_head       {cfg['n_head']}\n"
        f"d_model      {cfg['n_embd']}\n"
        f"head_dim     {cfg['n_embd'] // cfg['n_head']}\n"
        f"n_ctx        {cfg['n_positions']}\n"
        f"vocab_size   {cfg['vocab_size']}\n"
        f"ln_eps       {cfg.get('layer_norm_epsilon', 1e-5)}\n"
        f"activation   gelu_new (tanh approximation)\n"
        f"dtype        fp32\n"
        f"n_params     {total}\n"
        f"n_tensors    {len(plan)}\n"
        f"file_bytes   {actual}\n", encoding="utf-8")
    print(f"[{size}] {out_bin.name}: {total:,} params, {len(plan)} tensors, {actual / 1e9:.3f} GB", flush=True)


def main() -> None:
    sizes = sys.argv[1:] or ["small", "medium", "large", "xl"]
    for size in sizes:
        export(size)


if __name__ == "__main__":
    main()
