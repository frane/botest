#!/usr/bin/env python3
"""Can the score grade how much a text was worked over, per language, for whole texts and passages?

Held-out test splits only (never trained on): human, AI-written, and polished texts whose
edit ratio to their human original gives the level (labels.level_for_edit_ratio):
touch <5%, light 5-20%, polish 20-45%, rewrite >45%.

The score is the mean expected level (0-3) of the token head, no temperature. Four colour
groups: none (human or touch), yellow (light), orange (polish or rewrite), red (AI-written).
Three cuts per language are fitted on half A (sha1(id) % 2 == 0) and reported on half B.
A passage is 3-5 consecutive sentences scored on its own, two per document, carrying its
document's level (an approximation: one passage of a polished text may be untouched).

    MD=<model dir> python eval/levels/grade.py out.json
"""
import hashlib, itertools, json, os, random, re, statistics, sys
ROOT = os.path.join(os.path.dirname(__file__), "../..")
sys.path.insert(0, os.path.join(ROOT, "training/src"))
from botest_training.labels import level_for_edit_ratio, word_edit_ratio
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from sklearn.metrics import roc_auc_score

MD = os.environ.get("MD", os.path.expanduser("~/.cache/botest/models/botest-v1-r12"))
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MD)
if tok.pad_token is None:
    tok.pad_token = "<pad>"
model = AutoModelForTokenClassification.from_pretrained(MD, dtype=torch.float32).to(dev).eval()
SENT = re.compile(r"(?<=[.!?])\s+")
PER = int(os.environ.get("PER", "200"))
LANGS = os.environ.get("LANGS", "en,de,es,fr,it,nl,pl,pt,tr").split(",")
GROUP = {"human": 0, 0: 0, 1: 1, 2: 2, 3: 2, "ai": 3}
COL = ["none", "yellow", "orange", "red"]


@torch.no_grad()
def score(texts):
    out = []
    for i in range(0, len(texts), 16):
        enc = tok(texts[i:i + 16], return_tensors="pt", truncation=True, max_length=512, padding=True)
        m = enc["attention_mask"]
        p = model(**{k: v.to(dev) for k, v in enc.items()}).logits.float().softmax(-1).cpu()
        e = (p * torch.arange(4)).sum(-1)
        out += ((e * m).sum(1) / m.sum(1)).tolist()
    return out


def path(L):
    return os.path.join(ROOT, "training/runs/v1/heldout/test.jsonl" if L == "en" else f"training/runs/v1/lang/{L}/heldout/test.jsonl")


def fit_cuts(pts):
    vals = sorted(s for s, _ in pts)
    qs = sorted(set(vals[int(len(vals) * q / 60)] for q in range(1, 60)))
    best = None
    for c in itertools.combinations(qs, 3):
        a = sum(sum(s >= x for x in c) == g for s, g in pts) / len(pts)
        if best is None or a > best[0]:
            best = (a, c)
    return best[1]


def report(name, S, half):
    res = {}
    order = ["human", 0, 1, 2, 3, "ai"]
    res["median"] = {str(k): round(statistics.median(S[k]), 3) for k in order if S[k]}
    pairs = [("human", 0), (0, 1), (1, 2), (2, 3), (3, "ai"), ("human", 2), ("human", "ai"), (2, "ai")]
    res["auroc"] = {f"{a}|{b}": round(roc_auc_score([0] * len(S[a]) + [1] * len(S[b]), S[a] + S[b]), 3)
                    for a, b in pairs if S[a] and S[b]}
    A = [(s, GROUP[k]) for k in order for s, h in zip(S[k], half[k]) if h == 0]
    B = [(s, GROUP[k]) for k in order for s, h in zip(S[k], half[k]) if h == 1]
    cuts = fit_cuts(A)
    col = lambda s: sum(s >= x for x in cuts)
    res["cuts"] = [round(x, 3) for x in cuts]
    res["acc_B"] = round(sum(col(s) == g for s, g in B) / max(1, len(B)), 3)
    res["within_one_B"] = round(sum(abs(col(s) - g) <= 1 for s, g in B) / max(1, len(B)), 3)
    hb = [s for s, h in zip(S["human"], half["human"]) if h == 1]
    res["human_colour_B"] = {COL[c]: round(sum(col(s) == c for s in hb) / max(1, len(hb)), 3) for c in range(4)}
    ab = [s for s, h in zip(S["ai"], half["ai"]) if h == 1]
    res["ai_red_B"] = round(sum(col(s) == 3 for s in ab) / max(1, len(ab)), 3)
    return res


out = {}
for L in LANGS:
    rng = random.Random(20)
    rows = {k: [] for k in GROUP}
    for line in open(path(L)):
        r = json.loads(line)
        if r["label"] == "polished":
            ht = r.get("human_text")
            ratio = r.get("edit_ratio")
            if ratio is None:
                if not ht:
                    continue
                ratio = word_edit_ratio(ht, r["text"])
            k = level_for_edit_ratio(ratio)
        elif r["label"] in ("human", "ai"):
            k = r["label"]
        else:
            continue
        rows[k].append(r)
    D, P, hD, hP = {}, {}, {}, {}
    for k, v in rows.items():
        rng.shuffle(v)
        v = v[:PER]
        D[k] = score([r["text"] for r in v])
        hD[k] = [int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 2 for r in v]
        ptexts, ph = [], []
        for r, h in zip(v, hD[k]):
            ss = [s for s in SENT.split(r["text"]) if s.strip()]
            for _ in range(2):
                n = rng.randint(3, 5)
                if len(ss) < n:
                    break
                o = rng.randrange(0, len(ss) - n + 1)
                ptexts.append(" ".join(ss[o:o + n])); ph.append(h)
        P[k] = score(ptexts); hP[k] = ph
    out[L] = {"n": {str(k): len(D[k]) for k in D}, "text": report("text", D, hD), "passage": report("passage", P, hP)}
    t, p = out[L]["text"], out[L]["passage"]
    print(f"{L}: text acc {t['acc_B']} (±1 {t['within_one_B']}) human-not-none {1 - t['human_colour_B']['none']:.3f} ai-red {t['ai_red_B']} | "
          f"passage acc {p['acc_B']} (±1 {p['within_one_B']}) human-not-none {1 - p['human_colour_B']['none']:.3f} ai-red {p['ai_red_B']}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
