"""PyTorch reference logits for the Candle scorer (slice 3).

Runs the exported ModernBertForTokenClassification in f32 on CPU with eager
attention and writes one row per reference text: token ids and the full
per-token logits. The Rust f32 path must match these within
parity/tolerance.toml [f32_vs_pytorch].

    cd training && uv run python ../parity/make_reference_f32.py <model_dir> > ../parity/reference_f32.jsonl
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification
from tokenizers import Tokenizer


def main() -> None:
    d = Path(sys.argv[1])
    torch.manual_seed(0)
    model = AutoModelForTokenClassification.from_pretrained(d, attn_implementation="eager", torch_dtype=torch.float32)
    model.eval()
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    texts = Path(__file__).with_name("reference_texts.jsonl").read_text().splitlines()
    # One long text so local (sliding window) attention is exercised past its window.
    long = " ".join(json.loads(texts[2])["text"] for _ in range(20))
    rows = [json.loads(l) for l in texts] + [{"id": "long", "text": long}]
    with torch.no_grad():
        for r in rows:
            ids = tok.encode(r["text"]).ids
            x = torch.tensor([ids])
            logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0]
            print(json.dumps({"id": r["id"], "text": r["text"], "ids": ids, "logits": logits.tolist()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
