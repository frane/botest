"""Hard-negative mining: score a large unlabelled human corpus with a trained
checkpoint and keep the documents it wrongly rates moderate or heavy.

The output is normalised human records, ready to add to a data config. gen.py
--mode mirror on the same file then produces generated counterparts of exactly
those documents, so the next round sees both sides of each confusion.

    uv run python -m bloat_clearing_training.mine --ckpt runs/v1/ckpt --calibration runs/v1/calibration.json \
        --source wiki_en --limit 50000 --out runs/v1/mine/round1.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .sources import SOURCES
from .train import device_auto


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--source", required=True, help="a name from sources.SOURCES; must yield human rows")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cal = json.loads(Path(args.calibration).read_text())
    dev = device_auto()
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForTokenClassification.from_pretrained(args.ckpt).to(dev).eval()
    levels = torch.arange(model.config.num_labels, dtype=torch.float32, device=dev)
    top = float(model.config.num_labels - 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    kept = seen = 0
    with open(args.out, "w") as out, torch.no_grad():
        for r in SOURCES[args.source].load(args.limit, args.seed):
            if r["label"] != "human":
                continue
            seen += 1
            lc = cal["languages"].get(r["lang"], cal["default"])
            enc = tok(r["text"], truncation=True, max_length=args.max_len)
            logits = model(input_ids=torch.tensor([enc["input_ids"]], device=dev)).logits[0].float()
            s = ((torch.softmax(logits, -1) * levels).sum(-1) / top).clamp(1e-6, 1 - 1e-6)
            p = torch.sigmoid(torch.log(s / (1 - s)) / lc["temperature"])[1:-1]
            score = float(p.mean()) * lc["model_weight"]
            if score >= lc["thresholds"]["moderate"]:
                out.write(json.dumps({**r, "source": f"mine/{r['source']}", "mined_score": round(score, 4)}, ensure_ascii=False) + "\n")
                kept += 1
    print(f"{seen} human documents scored, {kept} kept as hard negatives")


if __name__ == "__main__":
    main()
