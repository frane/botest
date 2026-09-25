# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "transformers>=4.48", "numpy>=1.26"]
# ///
"""Independent detector 2: Binoculars, the perplexity family.

Ratio of a text's perplexity under a base model to its cross-perplexity between that
base model and its instruction-tuned sibling (Hans et al. 2024). Low ratio means the
text is unsurprising to one model in the way the other expects, which is what
generated text tends to look like. Nothing here shares features with our token head
or with the stylometry detector.

Frozen before any arm is generated: the model pair and the revision are fixed in the
output file, and thresholds are set per domain on held-out human text, never on the
arms being judged.

    uv run eval/selfcorrection/binoculars.py --texts arms.jsonl --out scores.jsonl
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-1.5B"
INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def scores(texts: list[str], base_id: str, inst_id: str, max_len: int) -> list[float]:
    dev = device()
    tok = AutoTokenizer.from_pretrained(base_id)
    base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32).to(dev).eval()
    inst = AutoModelForCausalLM.from_pretrained(inst_id, dtype=torch.float32).to(dev).eval()
    out = []
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(dev)
        if ids.shape[1] < 16:
            out.append(float("nan"))
            continue
        lb = base(ids).logits[:, :-1].float()
        li = inst(ids).logits[:, :-1].float()
        target = ids[:, 1:]
        # Perplexity of the text under the base model.
        ppl = torch.nn.functional.cross_entropy(lb.reshape(-1, lb.shape[-1]), target.reshape(-1))
        # Cross-perplexity: how surprising the base model's next-token distribution is
        # to its instruction-tuned sibling.
        x_ppl = -(torch.softmax(li, -1) * torch.log_softmax(lb, -1)).sum(-1).mean()
        out.append(float(ppl / x_ppl))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--field", default="text")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--instruct", default=INSTRUCT)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.texts).read_text().splitlines() if l.strip()]
    vals = scores([r[args.field] for r in rows], args.base, args.instruct, args.max_len)
    with open(args.out, "w") as f:
        for r, v in zip(rows, vals):
            f.write(json.dumps({**{k: r[k] for k in ("id", "arm", "domain") if k in r}, "binoculars": v}) + "\n")
    print(f"{len(rows)} texts scored with {args.base} against {args.instruct}; lower means more machine-like")


if __name__ == "__main__":
    main()
