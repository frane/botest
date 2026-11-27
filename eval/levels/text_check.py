#!/usr/bin/env python3
"""Whole-text colour as the release binary gives it, held out (half 1), with and without the
passage floor (red when red passages hold half the graded words, at least polished when
coloured ones do), on fixtures/levels (texts of one kind) and fixtures/levels_mixed.

Computed from botest-eval --dump files (grade_score and the passages column) through the
cuts in crates/botest-core/calibration/grade-r12.json, the same rule as the core.

    python eval/levels/text_check.py --levels lv/*.csv --mixed mx/*.csv
"""
import argparse, collections, csv, json, os
ROOT = os.path.join(os.path.dirname(__file__), "../..")
ap = argparse.ArgumentParser()
ap.add_argument("--levels", nargs="+", required=True)
ap.add_argument("--mixed", nargs="*", default=[])
ap.add_argument("--cuts", default=os.path.join(ROOT, "crates/botest-core/calibration/grade-r12.json"),
                help="grade cuts fitted by fit_colours.py --write; default the shipped ones")
a = ap.parse_args()
G = json.load(open(a.cuts))["grade"]
COL = {"human": 0, "touch": 0, "light": 0, "polish": 1, "rewrite": 1, "ai": 2}


def cut(s, c):
    return (s >= c["polished"]) + (s >= c["ai"])


def grades(r):
    L = r["lang"]
    base = cut(float(r["grade_score"]), G[L]["text"])
    W = A = P = 0
    for x in filter(None, r["passages"].split(";")):
        f = x.split(":")
        w, c = int(f[-2]), cut(float(f[-1]), G[L]["passage"])
        W, A, P = W + w, A + w * (c == 2), P + w * (c == 1)
    fl = 2 if W and A / W >= 0.5 else 1 if W and (A + P) / W >= 0.5 else 0
    return base, max(base, fl), (A / W if W else 0)


def rows(paths):
    for p in paths:
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            if r["grade_score"] and r["id"].split("|")[2] == "1":
                yield r


print("texts of one kind (fixtures/levels), half 1: human coloured / polished caught / ai red / right")
st = collections.defaultdict(collections.Counter)
for r in rows(a.levels):
    kind, g = r["id"].split("|")[:2]
    if kind != "text":
        continue
    b, f, _ = grades(r)
    for tag, v in (("before", b), ("after", f)):
        st[(r["lang"], tag)][(COL[g], v)] += 1
for (L, tag), c in sorted(st.items()):
    n = lambda k: max(1, sum(c[(k, v)] for v in range(3)))
    print(f"{L} {tag:6}  {(c[(0, 1)] + c[(0, 2)]) / n(0):5.1%}  {(c[(1, 1)] + c[(1, 2)]) / n(1):4.0%}  {c[(2, 2)] / n(2):4.0%}  "
          f"{(c[(0, 0)] / n(0) + c[(1, 1)] / n(1) + c[(2, 2)] / n(2)) / 3:4.0%}")
if a.mixed:
    truth = {}
    for f in os.listdir(os.path.join(ROOT, "fixtures/levels_mixed")):
        for line in open(os.path.join(ROOT, "fixtures/levels_mixed", f)):
            x = json.loads(line)
            truth[x["id"]] = x
    print("\nmixed texts (fixtures/levels_mixed), half 1, by true generated share: coloured / red, before -> after")
    m = collections.defaultdict(collections.Counter)
    for r in rows(a.mixed):
        x = truth[r["id"]]
        tb = len(x["text"].encode())
        share = sum(e - s for s, e in x["ai_spans"]) / tb
        band = "<25%" if share < 0.25 else "25-50%" if share < 0.5 else "50-75%" if share < 0.75 else ">=75%"
        b, f, _ = grades(r)
        c = m[band]
        c["n"] += 1
        c["bc"] += b >= 1; c["br"] += b == 2; c["fc"] += f >= 1; c["fr"] += f == 2
    for band in ("<25%", "25-50%", "50-75%", ">=75%"):
        c = m[band]
        if c["n"]:
            print(f"{band:7} n={c['n']:4}  coloured {c['bc'] / c['n']:4.0%} -> {c['fc'] / c['n']:4.0%}   red {c['br'] / c['n']:4.0%} -> {c['fr'] / c['n']:4.0%}")
