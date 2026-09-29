# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "transformers>=4.48", "safetensors>=0.4", "tokenizers>=0.20"]
# ///
"""What lower precision on the embedding table costs, measured on the parity texts.

The embedding table is 70% of this model's parameters and the only large tensor that is
never multiplied: it is a lookup, one row per token, so its error does not compound
through the network the way a matmul's does. Everything measured so far - Q8_0 moving
round 7's scores by 0.071 against a 0.05 bound - is about the linear layers, which were
quantised while the embeddings were left alone.

This asks the opposite question: leave the linear layers in f32 and round the embedding
table to 8, 6 and 4 bits. If 4 bits holds, the download drops by roughly half without
touching the part of the model that is sensitive.

    cd training && uv run python ../parity/embedding_precision.py <model dir>

Prints the genericness probability drift per setting, against the same bound the Q8
test uses.
"""

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForTokenClassification

BOUND = 0.05  # parity/tolerance.toml, [q8_vs_f32] max_abs_prob


def quantise(w: torch.Tensor, bits: int, group: int = 32) -> torch.Tensor:
    """Symmetric group-wise rounding, the same shape of scheme as Q8_0: a scale per
    group of `group` values along the row, values rounded to `bits` and multiplied back."""
    rows, cols = w.shape
    pad = (-cols) % group
    if pad:
        w = torch.cat([w, torch.zeros(rows, pad, dtype=w.dtype)], dim=1)
    g = w.reshape(rows, -1, group).float()
    top = 2 ** (bits - 1) - 1
    scale = g.abs().amax(-1, keepdim=True) / top
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    q = (torch.sign(g * inv) * torch.floor((g * inv).abs() + 0.5)).clamp(-top - 1, top)
    out = (q * scale).reshape(rows, -1)
    return out[:, :cols] if pad else out


def genericness(logits: torch.Tensor) -> torch.Tensor:
    p = logits.softmax(-1)
    return (p * torch.arange(p.shape[-1], dtype=p.dtype)).sum(-1) / (p.shape[-1] - 1)


def main() -> None:
    d = Path(sys.argv[1])
    texts = [json.loads(l) for l in (Path(__file__).with_name("reference_texts.jsonl")).read_text().splitlines()]
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    ids = [tok.encode(t["text"]).ids for t in texts]

    model = AutoModelForTokenClassification.from_pretrained(d, attn_implementation="eager", dtype=torch.float32).eval()
    emb = None
    for name, p in model.named_parameters():
        if "tok_embeddings" in name or ("embeddings" in name and p.dim() == 2 and p.shape[0] > 1000):
            emb, emb_name = p, name
            break
    if emb is None:
        raise SystemExit("no embedding table found")
    original = emb.detach().clone()
    print(f"embedding table {emb_name}: {tuple(emb.shape)}, {emb.numel() / 1e6:.1f}M parameters", file=sys.stderr)

    with torch.no_grad():
        base = [genericness(model(input_ids=torch.tensor([i])).logits[0]) for i in ids]

    print("| embedding precision | worst probability drift | bound | table size |")
    print("|---|---|---|---|")
    full = emb.numel() * 4 / 1e6
    print(f"| f32 (shipped) | 0.000 | {BOUND} | {full:.0f} MB |")
    for bits in (8, 6, 4):
        with torch.no_grad():
            emb.copy_(quantise(original, bits))
            worst = 0.0
            for i, row in zip(ids, base):
                got = genericness(model(input_ids=torch.tensor([i])).logits[0])
                worst = max(worst, float((got - row).abs().max()))
        # a scale per group of 32 costs 16 bits on top of the quantised values
        size = emb.numel() * (bits / 8 + 2 / 32) / 1e6
        print(f"| {bits}-bit | {worst:.3f} | {BOUND} | {size:.0f} MB |")
    with torch.no_grad():
        emb.copy_(original)


if __name__ == "__main__":
    main()
