#!/usr/bin/env python3
"""Cut the passages the release binary drew in fixtures/levels_mixed out as texts of their own.

Reads botest-eval --dump files of fixtures/levels_mixed/*.jsonl (the `passages` column holds
start:end:words:grade_score, byte offsets) and writes one JSONL per language whose rows are
those passages, ids `<document id>#<start>:<end>`, so botest-eval can score each standalone,
the way the binary grades a passage. fit_colours.py --mixed reads the resulting dumps.

    python eval/levels/mixed_passages.py --out DIR dump/*.csv
"""
import argparse, csv, json, os
ROOT = os.path.join(os.path.dirname(__file__), "../..")
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("dumps", nargs="+")
a = ap.parse_args()
docs = {}
for f in os.listdir(os.path.join(ROOT, "fixtures/levels_mixed")):
    for line in open(os.path.join(ROOT, "fixtures/levels_mixed", f)):
        r = json.loads(line)
        docs[r["id"]] = r
os.makedirs(a.out, exist_ok=True)
for p in a.dumps:
    out, L = [], None
    for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
        L = r["lang"]
        b = docs[r["id"]]["text"].encode()
        for x in filter(None, r["passages"].split(";")):
            s, e = x.split(":")[:2]
            out.append(dict(id=f"{r['id']}#{s}:{e}", lang=L, label="human", domain="mixed", text=b[int(s):int(e)].decode()))
    if L:
        open(os.path.join(a.out, f"{L}.jsonl"), "w").write("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
        print(L, len(out))
