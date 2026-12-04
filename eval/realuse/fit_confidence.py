#!/usr/bin/env python3
"""Fit a calibrated AI likelihood on a model's grade_score: of the texts scoring like this
one, what share were generated. Monotone (isotonic) in the score within each length band, pooled over languages, at
equal priors (human and generated sides weighted to the same total), so the number answers
"how much more like generated text than human text is this", not "how common is AI".

Fit set, none of it in any test set:
  human:     human_email_heldout.jsonl rows not in fixtures/realuse/human_email.jsonl;
             fixtures/levels half 0 human, touched and lightly edited texts
  generated: the round 18 generated emails (training data for round 18 only, never seen by
             rounds 12 or 17); fixtures/levels half 0 generated and polished texts
Texts under 30 words are left out: the model does not score them.

    python eval/realuse/fit_confidence.py --server http://127.0.0.1:8177 --round r17 \
        --out crates/botest-core/calibration/confidence-r17.json
"""
import argparse, collections, glob, json, os, random, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(__file__), "../..")
LANGS = ["de", "en", "es", "fr", "it", "nl", "pl", "pt", "tr"]
ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True)
ap.add_argument("--round", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--per-lang", type=int, default=300)
ap.add_argument("--cache")
a = ap.parse_args()
rng = random.Random(0)

def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]

test_ids = {r["id"] for r in jl(f"{ROOT}/fixtures/realuse/human_email.jsonl")}
fit = []   # (lang, is_ai, source, text)
by = collections.defaultdict(list)
for r in jl(f"{ROOT}/training/runs/email/human_email_heldout.jsonl"):
    if r["id"] not in test_ids and len(r["text"].split()) >= 30:
        by[r["lang"]].append(r["text"])
for l in LANGS:
    fit += [(l, 0, "email", t) for t in rng.sample(by[l], min(a.per_lang, len(by[l])))]
by = collections.defaultdict(list)
for p in glob.glob(f"{ROOT}/training/runs/v1/gen/r18/out_*.jsonl"):
    for r in jl(p):
        if len(r["text"].split()) >= 30:
            by[r["lang"]].append(r["text"])
for l in LANGS:
    fit += [(l, 1, "email", t) for t in rng.sample(by[l], min(a.per_lang, len(by[l])))]
for l in LANGS:
    for r in jl(f"{ROOT}/fixtures/levels/{l}.jsonl"):
        kind, grade, half = r["id"].split("|")[:3]
        if kind == "text" and half == "0":
            fit.append((l, 0 if grade in ("human", "touch", "light") else 1, "levels", r["text"]))
print(len(fit), "texts to score", collections.Counter((f[0], f[1]) for f in fit))

def score(t):
    req = urllib.request.Request(a.server + "/score", data=json.dumps({"text": t}).encode(),
                                 headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["doc"].get("grade_score")

if a.cache and os.path.exists(a.cache):
    scores = json.load(open(a.cache))
else:
    with ThreadPoolExecutor(4) as ex:
        scores = list(ex.map(score, [f[3] for f in fit]))
    if a.cache:
        json.dump(scores, open(a.cache, "w"))

BANDS = [30, 60, 120]          # word-count bands: [30,60), [60,120), [120,inf)
CUTS = [0.08, 0.15, 0.3, 1.0]   # score bins; below 0.08 is the human floor and its noise

def band(words):
    return sum(words >= b for b in BANDS) - 1

def sbin(x):
    return sum(x >= c for c in CUTS)

def pav(vals, ws):
    """Weighted isotonic (increasing) fit over ordered bins."""
    blocks = [[v, w, 1] for v, w in zip(vals, ws)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks.pop(i + 1)
            w = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / w, w, a[2] + b[2]]
            i = max(i - 1, 0)
        else:
            i += 1
    return [v for v, _, n in blocks for _ in range(n)]

# Pooled over languages (one language's few hundred texts are too few per bin), equal
# priors: within each band, every (source, human|generated) group carries the same weight.
rows = [(len(f[3].split()), f[2], f[1], s) for f, s in zip(fit, scores) if s is not None]
table = []
for bi in range(len(BANDS)):
    r = [x for x in rows if band(x[0]) == bi]
    n = collections.Counter((x[1], x[2]) for x in r)
    w = collections.defaultdict(float); ai = collections.defaultdict(float)
    for words, src, y, s in r:
        k = sbin(s); wt = 1 / n[(src, y)]
        w[k] += wt; ai[k] += wt * y
    vals = [ai[k] / w[k] if w[k] else 0.5 for k in range(len(CUTS) + 1)]
    fitv = pav(vals, [w[k] for k in range(len(CUTS) + 1)])
    table.append([round(v, 3) for v in fitv])
    print(f"words>={BANDS[bi]}", dict(n), [f"{v:.0%}" for v in fitv])

version = json.load(urllib.request.urlopen(a.server + "/health"))["calibration"]["version"]
out = {"for_calibration": version, "rule": __doc__.split("\n\n")[0].replace("\n", " "),
       "bands": BANDS, "cuts": CUTS, "table": table}
json.dump(out, open(a.out, "w"), indent=1)
print("wrote", a.out)
