"""F9 — Dump every intermediate tensor of HF GPT-2 (PyTorch, FP32) for layer-by-layer comparison.

Owner: Syed Farhan Ali (F9)

Tensor names match the C++ Dumper (docs/05-plan.md §3.3):
  emb, L{i}.ln1, L{i}.qkv, L{i}.attn (merged heads, before c_proj), L{i}.attnproj, L{i}.res1, L{i}.ln2,
  L{i}.fc (before GELU), L{i}.gelu, L{i}.fcproj, L{i}.out, lnf, logits   — each [T, cols]

Usage:
  python verify/dump_reference.py --model small --prompt story            # -> verify/ref/small/story/
  python verify/dump_reference.py --model small --all                      # every prompt in prompts.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SIZES, load_hf_model, load_prompts, prompt_ids, write_tensor_dir  # noqa: E402


def round_like_fp16_engine(model, keep: list, kv: bool) -> None:
    """Makes PyTorch use exactly what `gpt2.exe --dtype fp16` stores in FP16 (weight matrices, LM head, cached K and V), with
    FP32 arithmetic. Embeddings, LayerNorm and biases stay FP32. Separates inherent FP16 rounding from kernel bugs."""
    def r(t):
        return t.half().float()
    for blk in model.transformer.h:
        for m in (blk.attn.c_attn, blk.attn.c_proj, blk.mlp.c_fc, blk.mlp.c_proj):
            m.weight.data = r(m.weight.data)
    model.lm_head.weight = torch.nn.Parameter(r(model.transformer.wte.weight.data))  # untie: only the head is rounded
    for blk in model.transformer.h if kv else ():
        def hook(_m, _i, out, d=model.config.n_embd):  # the dump hook runs first and records the unrounded qkv
            out = out.clone()
            out[..., d:] = r(out[..., d:])
            return out
        keep.append((blk.attn.c_attn, hook))


@torch.no_grad()
def dump(model, ids: list[int], out_dir: Path, device: str, extra_hooks=()) -> None:
    captured: dict[str, torch.Tensor] = {}
    hooks = []

    def save(name):
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = t.detach()
        return hook

    def save_input(name):
        def pre_hook(_mod, inp):
            captured[name] = inp[0].detach()
        return pre_hook

    tr = model.transformer
    hooks.append(tr.drop.register_forward_hook(save("emb")))
    for i, blk in enumerate(tr.h):
        p = f"L{i}."
        hooks += [
            blk.ln_1.register_forward_hook(save(p + "ln1")),
            blk.attn.c_attn.register_forward_hook(save(p + "qkv")),
            blk.attn.c_proj.register_forward_pre_hook(save_input(p + "attn")),
            blk.attn.c_proj.register_forward_hook(save(p + "attnproj")),
            blk.ln_2.register_forward_pre_hook(save_input(p + "res1")),
            blk.ln_2.register_forward_hook(save(p + "ln2")),
            blk.mlp.c_fc.register_forward_hook(save(p + "fc")),
            blk.mlp.act.register_forward_hook(save(p + "gelu")),
            blk.mlp.c_proj.register_forward_hook(save(p + "fcproj")),
            blk.register_forward_hook(save(p + "out")),
        ]
    hooks.append(tr.ln_f.register_forward_hook(save("lnf")))

    hooks += [m.register_forward_hook(h) for m, h in extra_hooks]
    out = model(torch.tensor([ids], device=device), use_cache=False)
    for h in hooks:
        h.remove()

    order = ["emb"]
    for i in range(len(tr.h)):
        order += [f"L{i}.{n}" for n in
                  ("ln1", "qkv", "attn", "attnproj", "res1", "ln2", "fc", "gelu", "fcproj", "out")]
    order.append("lnf")
    tensors = [(n, captured[n][0].float().cpu().numpy()) for n in order]
    tensors.append(("logits", out.logits[0].float().cpu().numpy()))
    write_tensor_dir(out_dir, tensors)
    (out_dir / "ids.txt").write_text(",".join(map(str, ids)) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=SIZES, default="small")
    ap.add_argument("--prompt", help="prompt name from verify/prompts.json")
    ap.add_argument("--all", action="store_true", help="dump every prompt in prompts.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp16-rounded", choices=("fp16", "fp16w"), help="same FP16 storage rounding as gpt2.exe --dtype X")
    ap.add_argument("--out", type=Path, default=ROOT / "verify" / "ref")
    args = ap.parse_args()

    prompts = load_prompts()
    if not args.all:
        prompts = [p for p in prompts if p["name"] == (args.prompt or "story")]
        if not prompts:
            sys.exit(f"unknown prompt {args.prompt!r}")
    model = load_hf_model(args.model, args.device)
    extra: list = []
    if args.fp16_rounded:
        round_like_fp16_engine(model, extra, args.fp16_rounded == "fp16")
    for p in prompts:
        ids = prompt_ids(p["text"])
        out_dir = args.out / args.model / p["name"]
        dump(model, ids, out_dir, args.device, extra)
        print(f"[{args.model}/{p['name']}] {len(ids)} tokens -> {out_dir}")


if __name__ == "__main__":
    main()
