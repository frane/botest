"""PyTorch reference with Q8_0-rounded weights (slice 3).

Rounds the same matrices the Rust scorer quantises - every linear layer whose input
width is a multiple of 32, except the classifier and except the layers `model.toml`
lists in `f32_layers`, which the scorer keeps in f32 - exactly as ggml's Q8_0 does:
blocks of 32 along the input dimension, scale d = absmax / 127 in f32 for
rounding, stored and applied as f16. Activations stay f32. The Rust
Precision::Q8_0Weights path must match this within [q8_weights_vs_pytorch].

    cd training && uv run python ../parity/make_reference_q8w.py <model_dir> > ../parity/reference_q8w.jsonl
"""

import json
import sys
from pathlib import Path

import tomllib

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForTokenClassification


def q8_0(w: torch.Tensor) -> torch.Tensor:
    o, i = w.shape
    b = w.reshape(o, i // 32, 32).float()
    d = b.abs().amax(-1, keepdim=True) / 127.0
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    x = b * inv
    # ggml and Candle use roundf: halves round away from zero, unlike torch.round.
    q = (torch.sign(x) * torch.floor(x.abs() + 0.5)).clamp(-127, 127)
    return (q * d.half().float()).reshape(o, i)


def main() -> None:
    d = Path(sys.argv[1])
    manifest = tomllib.loads((d / "model.toml").read_text()) if (d / "model.toml").exists() else {}
    keep_f32 = manifest.get("f32_layers", [])
    model = AutoModelForTokenClassification.from_pretrained(d, attn_implementation="eager", dtype=torch.float32).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in keep_f32):
                continue
            if p.dim() == 2 and "classifier" not in name and "embeddings" not in name and p.shape[1] % 32 == 0:
                p.copy_(q8_0(p))
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    rows = [json.loads(l) for l in Path(__file__).with_name("reference_texts.jsonl").read_text().splitlines()]
    with torch.no_grad():
        for r in rows:
            ids = tok.encode(r["text"]).ids
            x = torch.tensor([ids])
            logits = model(input_ids=x).logits[0]
            print(json.dumps({"id": r["id"], "text": r["text"], "ids": ids, "logits": logits.tolist()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
