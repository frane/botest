#!/usr/bin/env python3
"""Write fixtures/levels/<lang>.jsonl: graded held-out texts and passages for fitting colours.

Seed 20; up to 600 human texts and 200 of every other grade per language. Every row is labelled `human` so
botest-eval scores and dumps it; the truth travels in the id:
    <kind>|<grade>|<half>|<source id>|<n>
kind is `text` or `passage`; grade is human, touch, light, polish, rewrite or ai; half is
sha1(source id) % 2 (0 fits the cuts, 1 reports them).
"""
import hashlib, json, os, random, re, sys
ROOT = os.path.join(os.path.dirname(__file__), "../..")
sys.path.insert(0, os.path.join(ROOT, "training/src"))
from botest_training.labels import level_for_edit_ratio, word_edit_ratio
SENT = re.compile(r"(?<=[.!?])\s+")
NAME = {0: "touch", 1: "light", 2: "polish", 3: "rewrite", "human": "human", "ai": "ai"}
for L in "en,de,es,fr,it,nl,pl,pt,tr".split(","):
    src = os.path.join(ROOT, "training/runs/v1/heldout/test.jsonl" if L == "en" else f"training/runs/v1/lang/{L}/heldout/test.jsonl")
    rng = random.Random(20)
    rows = {k: [] for k in NAME}
    for line in open(src):
        r = json.loads(line)
        if r["label"] == "polished":
            ratio = r.get("edit_ratio")
            if ratio is None:
                if not r.get("human_text"):
                    continue
                ratio = word_edit_ratio(r["human_text"], r["text"])
            k = level_for_edit_ratio(ratio)
        elif r["label"] in ("human", "ai"):
            k = r["label"]
        else:
            continue
        rows[k].append(r)
    out = []
    for k, v in rows.items():
        rng.shuffle(v)
        for r in v[: 600 if k == "human" else 200]:
            h = int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 2
            base = dict(lang=L, label="human", domain=r.get("domain") or "unknown")
            out.append(dict(base, id=f"text|{NAME[k]}|{h}|{r['id']}|0", text=r["text"]))
            ss = [s for s in SENT.split(r["text"]) if s.strip()]
            for j in range(2):
                n = rng.randint(3, 5)
                if len(ss) < n:
                    break
                o = rng.randrange(0, len(ss) - n + 1)
                out.append(dict(base, id=f"passage|{NAME[k]}|{h}|{r['id']}|{j}", text=" ".join(ss[o:o + n])))
    p = os.path.join(ROOT, f"fixtures/levels/{L}.jsonl")
    open(p, "w").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    print(L, len(out))
