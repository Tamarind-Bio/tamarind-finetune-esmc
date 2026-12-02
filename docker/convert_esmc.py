#!/usr/bin/env python3
# Vendored, unchanged except for this header, one docstring line that named an internal bucket and the example
# paths: Tamarind's
# convert_esmc.py from the ESMC image build, tamarind-tools-esm-c commit 766d6d53c1160f72f2f8ff9500ed31c8ae55912f
# (2026-05-27). Copyright 2026 Tamarind, Apache-2.0 (Tamarind's own code). Run at IMAGE BUILD time by the Dockerfile
# (the built-in tool ran it on first use at run time and cached the result).
# ruff: noqa: C408
"""
convert_esmc.py — convert EvolutionaryScale ESMC `.pth` weights to the
HuggingFace safetensors layout consumed by the Biohub `transformers-biohub-partners`
fork's `ESMCModel` / `ESMCForMaskedLM`.

This is a pure-rename pass (no math, no reshape) and produces bit-exact output:
every source tensor lands at a renamed target key with the same shape and dtype.
The naming difference between the two layouts is purely the TransformerEngine
key convention used by the HF fork's `_PyTorchLayerNormLinear` / `_PyTorchLayerNormMLP`
fallback (which the fork loads regardless of whether `transformer_engine` is installed).

Reference for the source layout: github.com/evolutionaryscale/esm
    - esm/models/esmc.py        (ESMC: embed + transformer + sequence_head)
    - esm/layers/transformer_stack.py  (transformer.blocks[N] + transformer.norm)
    - esm/layers/blocks.py      (UnifiedTransformerBlock: .attn, .ffn)
    - esm/layers/attention.py   (MultiHeadAttention: layernorm_qkv = Seq(LN, Linear),
                                  out_proj = Linear, q_ln/k_ln = LayerNorm)

Reference for the target layout: the 6B HF checkpoint (1048-key index inspected on 2026-05-26). Per
block: layernorm_qkv.{weight, layer_norm_weight, layer_norm_bias},
out_proj.weight, q_ln.weight, k_ln.weight, ffn.{fc1_weight, fc2_weight,
layer_norm_weight, layer_norm_bias}. `_extra_state` keys (TE bookkeeping) are
not emitted — the fork's load report lists them as UNEXPECTED and discards them.

Usage:
    python convert_esmc.py \\
        --pth   /opt/esmc/esmc_300m_2024_12_v0.pth \\
        --size  300m \\
        --out   /opt/esmc/hf/300m-mlm \\
        --model-cls mlm \\
        [--tokenizer-src <dir with tokenizer.json>]

The optional --tokenizer-src copies `tokenizer.json`, `tokenizer_config.json`,
and `special_tokens_map.json` into --out so AutoTokenizer.from_pretrained(--out)
works without extra steps. The ESMC tokenizer is shared across sizes; any
correct biohub-esmc / esmc-300m-2024-12 / esmc-600m-2024-12 dir works as source.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import torch
from safetensors.torch import save_file

# ---------------------------------------------------------------------------
# Architecture hyperparameters per size (read from EvolutionaryScale pretrained
# configs and confirmed against the 6B HF config.json on 2026-05-26).
# ---------------------------------------------------------------------------
SIZE_TO_HPARAMS = {
    "300m": dict(d_model=960,  n_heads=15, n_layers=30),
    "600m": dict(d_model=1152, n_heads=18, n_layers=36),
    "6b":   dict(d_model=2560, n_heads=40, n_layers=80),
}

# ---------------------------------------------------------------------------
# Per-block sub-key rewrites. Source paths begin with "transformer.blocks.{N}."
# and target paths begin with "esmc.transformer.blocks.{N}." — the part after
# the layer index gets rewritten according to this table.
#
# Bias entries are included so the converter works for variants where the
# fork's `bias=True` blocks ship; the public 300M/600M/6B checkpoints all use
# bias=False on attention and FFN linears, so most of these rows are no-ops
# in practice.
# ---------------------------------------------------------------------------
PER_BLOCK_SUB_MAP = {
    # attention: layernorm_qkv = nn.Sequential(LayerNorm, Linear)
    "attn.layernorm_qkv.0.weight": "attn.layernorm_qkv.layer_norm_weight",
    "attn.layernorm_qkv.0.bias":   "attn.layernorm_qkv.layer_norm_bias",
    "attn.layernorm_qkv.1.weight": "attn.layernorm_qkv.weight",
    "attn.layernorm_qkv.1.bias":   "attn.layernorm_qkv.bias",
    # attention: output projection
    "attn.out_proj.weight": "attn.out_proj.weight",
    "attn.out_proj.bias":   "attn.out_proj.bias",
    # attention: QK LayerNorm
    "attn.q_ln.weight": "attn.q_ln.weight",
    "attn.q_ln.bias":   "attn.q_ln.bias",
    "attn.k_ln.weight": "attn.k_ln.weight",
    "attn.k_ln.bias":   "attn.k_ln.bias",
    # FFN: nn.Sequential(LayerNorm, Linear, SwiGLU, Linear)
    # source indices 0, 1, 2 (=SwiGLU, no params), 3
    "ffn.0.weight": "ffn.layer_norm_weight",
    "ffn.0.bias":   "ffn.layer_norm_bias",
    "ffn.1.weight": "ffn.fc1_weight",
    "ffn.1.bias":   "ffn.fc1_bias",
    "ffn.3.weight": "ffn.fc2_weight",
    "ffn.3.bias":   "ffn.fc2_bias",
}

# Top-level (non-block) rewrites.
TOP_LEVEL_MAP = {
    "embed.weight":            "esmc.embed.weight",
    "transformer.norm.weight": "esmc.transformer.norm.weight",
    "transformer.norm.bias":   "esmc.transformer.norm.bias",
    # The MLM head ("sequence_head" in source) is a 4-stage Sequential:
    # Linear(d_model, d_model), GELU, LayerNorm(d_model), Linear(d_model, vocab=64).
    # HF target keeps the same 0/2/3 indexing under the new name `lm_head`.
    "sequence_head.0.weight": "lm_head.0.weight",
    "sequence_head.0.bias":   "lm_head.0.bias",
    "sequence_head.2.weight": "lm_head.2.weight",
    "sequence_head.2.bias":   "lm_head.2.bias",
    "sequence_head.3.weight": "lm_head.3.weight",
    "sequence_head.3.bias":   "lm_head.3.bias",
}


def convert_key(src: str) -> str | None:
    """Return the HF target key for a source key, or None if unmappable."""
    if src in TOP_LEVEL_MAP:
        return TOP_LEVEL_MAP[src]
    parts = src.split(".")
    if len(parts) >= 4 and parts[0] == "transformer" and parts[1] == "blocks":
        layer_idx = parts[2]
        sub = ".".join(parts[3:])
        new_sub = PER_BLOCK_SUB_MAP.get(sub)
        if new_sub is not None:
            return f"esmc.transformer.blocks.{layer_idx}.{new_sub}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pth", required=True, type=pathlib.Path,
                    help="Source ESMC .pth weights (e.g. biohub/esmc-300m-2024-12 mirror).")
    ap.add_argument("--size", required=True, choices=sorted(SIZE_TO_HPARAMS),
                    help="ESMC variant the .pth contains.")
    ap.add_argument("--out", required=True, type=pathlib.Path,
                    help="Output dir to receive model.safetensors + config.json.")
    ap.add_argument("--model-cls", choices=("mlm", "base"), default="mlm",
                    help="Whether the config.json should declare ESMCForMaskedLM "
                         "(mlm; default) or ESMCModel (base). The same weights "
                         "load under either; AutoModel ignores the lm_head keys.")
    ap.add_argument("--tokenizer-src", type=pathlib.Path, default=None,
                    help="Optional dir to copy tokenizer.json / tokenizer_config.json "
                         "/ special_tokens_map.json from. ESMC's tokenizer is shared "
                         "across all sizes; biohub-esmc or any sized variant works.")
    args = ap.parse_args()

    if not args.pth.exists():
        print(f"ERROR: --pth not found: {args.pth}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[convert_esmc] loading {args.pth} ...", flush=True)
    sd = torch.load(args.pth, map_location="cpu", weights_only=True)
    # Some checkpoints wrap state_dict under "model"; unwrap if present.
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    if not isinstance(sd, dict) or not all(isinstance(v, torch.Tensor) for v in sd.values()):
        print("ERROR: .pth did not load to a {str: Tensor} dict (state_dict).", file=sys.stderr)
        return 2

    new_sd: dict[str, torch.Tensor] = {}
    unknown: list[str] = []
    for k, v in sd.items():
        nk = convert_key(k)
        if nk is None:
            unknown.append(k)
            continue
        # safetensors requires contiguous tensors and rejects shared storage.
        new_sd[nk] = v.detach().contiguous().clone()
    if unknown:
        print(f"ERROR: {len(unknown)} source keys had no HF mapping; first 10: {unknown[:10]}",
              file=sys.stderr)
        return 3

    # Sanity: expected key count for the given size.
    hp = SIZE_TO_HPARAMS[args.size]
    # 30/36/80 layers × (3 layernorm_qkv + 1 out_proj + 2 q_ln/k_ln + 4 ffn = 10) + 8 top-level
    expected = hp["n_layers"] * 10 + 8
    if len(new_sd) != expected:
        print(f"WARNING: produced {len(new_sd)} keys; expected {expected} for {args.size}. "
              f"(Either an extra/missing key, or the checkpoint diverges from the standard layout.)",
              file=sys.stderr)

    total_bytes = sum(t.numel() * t.element_size() for t in new_sd.values())
    print(f"[convert_esmc] renamed {len(sd)} keys -> {len(new_sd)} HF keys, {total_bytes/1e9:.2f} GB",
          flush=True)

    out_safe = args.out / "model.safetensors"
    print(f"[convert_esmc] writing {out_safe} ...", flush=True)
    save_file(new_sd, str(out_safe))

    # Write config.json. mask_token_id=32 corrects the bug in the original 6B
    # config (which shipped with 31, the `|` chain-break token); 32 is `<mask>`
    # per the fork's tokenization_esmc.py.
    arch = "ESMCForMaskedLM" if args.model_cls == "mlm" else "ESMCModel"
    config = {
        "architectures": [arch],
        "model_type": "esmc",
        "vocab_size": 64,
        "d_model": hp["d_model"],
        "n_heads": hp["n_heads"],
        "n_layers": hp["n_layers"],
        "pad_token_id": 1,
        "mask_token_id": 32,
        "classifier_dropout": 0.1,
        "initializer_range": 0.02,
        "tie_word_embeddings": False,
        "dtype": "float32",
    }
    with open(args.out / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"[convert_esmc] wrote config.json ({arch})", flush=True)

    if args.tokenizer_src is not None:
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = args.tokenizer_src / name
            dst = args.out / name
            if src.exists():
                shutil.copy(src, dst)
                print(f"[convert_esmc] copied {name}", flush=True)
            else:
                print(f"[convert_esmc] WARNING: {name} not in {args.tokenizer_src}; skipped", flush=True)

    print(f"[convert_esmc] done. {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
