#!/usr/bin/env python3
"""Score fixtures/levels/*.jsonl with the head's mean expected level (0-3, no temperature)
and write the same CSV shape as botest-eval --dump, so fit_colours.py reads both.

    MD=<model dir> python eval/levels/raw_dump.py out.csv
"""
import json, os, sys, glob
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
ROOT = os.path.join(os.path.dirname(__file__), "../..")
MD = os.environ.get("MD", os.path.expanduser("~/.cache/botest/models/botest-v1-r12"))
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MD)
if tok.pad_token is None:
    tok.pad_token = "<pad>"
model = AutoModelForTokenClassification.from_pretrained(MD, dtype=torch.float32).to(dev).eval()
out = open(sys.argv[1], "w")
out.write(f"# raw mean expected level, model={MD}\nid,lang,label,domain,words,score,attacks\n")
for p in sorted(glob.glob(os.path.join(ROOT, "fixtures/levels/*.jsonl"))):
    rows = [json.loads(l) for l in open(p)]
    for i in range(0, len(rows), 16):
        b = rows[i:i + 16]
        enc = tok([r["text"] for r in b], return_tensors="pt", truncation=True, max_length=512, padding=True)
        m = enc["attention_mask"]
        with torch.no_grad():
            pr = model(**{k: v.to(dev) for k, v in enc.items()}).logits.float().softmax(-1).cpu()
        e = ((pr * torch.arange(4)).sum(-1) * m).sum(1) / m.sum(1)
        for r, s in zip(b, e.tolist()):
            out.write(f"{r['id']},{r['lang']},human,{r['domain']},{len(r['text'].split())},{s:.6f},\n")
    print(p, flush=True)
