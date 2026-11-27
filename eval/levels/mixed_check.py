#!/usr/bin/env python3
"""Check the passage colours where the truth is known: fixtures/levels_mixed scored by
botest-eval --dump, read through the cuts in crates/botest-core/calibration/grade-r12.json.

A passage counts as generated when at least half its bytes fall inside `ai_spans`, as
human when none do; the rest (straddling a boundary) are counted apart. Reported per
language on half 1 of the groups (the cuts never saw these texts in any case: they were
fitted on homogeneous texts). The AI share is words in red passages over graded words,
compared with the true generated share of those words.

    python eval/levels/mixed_check.py dump/*.csv
"""
import argparse, collections, csv, json, os
ROOT = os.path.join(os.path.dirname(__file__), "../..")
ap = argparse.ArgumentParser()
ap.add_argument("dumps", nargs="+")
ap.add_argument("--cuts", default=os.path.join(ROOT, "crates/botest-core/calibration/grade-r12.json"),
                help="grade cuts fitted by fit_colours.py --write; default the shipped ones")
a = ap.parse_args()
cuts = json.load(open(a.cuts))["grade"]
truth = {}
for L in cuts:
    p = os.path.join(ROOT, f"fixtures/levels_mixed/{L}.jsonl")
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            truth[r["id"]] = r["ai_spans"]
tot = collections.defaultdict(collections.Counter)
err = collections.defaultdict(list)
for path in a.dumps:
    for r in csv.DictReader(l for l in open(path) if not l.startswith("#")):
        if r["id"] not in truth or r["id"].split("|")[2] != "1":
            continue
        L, c = r["lang"], cuts[r["lang"]]["passage"]
        spans = truth[r["id"]]
        w_all = w_red = w_true = 0
        for x in filter(None, r["passages"].split(";")):
            a, b, w, g = x.split(":")
            a, b, w, g = int(a), int(b), int(w), float(g)
            ov = sum(max(0, min(b, e) - max(a, s)) for s, e in spans) / max(1, b - a)
            col = (g >= c["polished"]) + (g >= c["ai"])
            kind = "gen" if ov >= 0.5 else "hum" if ov == 0 else "edge"
            t = tot[L]
            t[kind] += 1
            t[kind + "_red"] += col == 2
            t[kind + "_col"] += col >= 1
            w_all += w
            w_red += w * (col == 2)
            w_true += w * ov
        if w_all:
            err[L].append(abs(w_red - w_true) / w_all)
print("lang  generated passages: red / any colour   human passages: any colour   AI share error (mean abs, pts)")
for L, t in sorted(tot.items()):
    print(f"{L}    {t['gen_red']/max(1,t['gen']):4.0%} / {t['gen_col']/max(1,t['gen']):4.0%} (n={t['gen']:3})"
          f"      {t['hum_col']/max(1,t['hum']):5.1%} (n={t['hum']:3})       {100*sum(err[L])/max(1,len(err[L])):.0f}")
