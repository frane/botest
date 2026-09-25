# /// script
# requires-python = ">=3.11"
# dependencies = ["scikit-learn>=1.5", "numpy>=1.26"]
# ///
"""Independent detector 1: stylometry, a different feature family from ours.

Logistic regression over Biber-style surface features: function-word rates,
punctuation rates, sentence and word length statistics, type-token ratio, and
contraction and hedge rates. No neural model, no perplexity, no overlap with the
token head, so a gain that shows here is not our own detector agreeing with itself.

Fitted once on the dev split (arm A0 against the human references) and then frozen:
`fit` writes the coefficients, `score` only reads them.

    uv run eval/selfcorrection/style_detector.py fit --human ... --machine ... --out style.json
    uv run eval/selfcorrection/style_detector.py score --model style.json --texts a.jsonl
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

FUNCTION_WORDS = (
    "the a an and or but if while of to in for on with at by from as that which who whom this these those "
    "is are was were be been being have has had do does did not no nor so than then there here it its they "
    "them their you your we our i me my he she his her would could should may might must can will just very"
).split()
SENT = re.compile(r"[.!?]+(?:\s|$)")
WORD = re.compile(r"[A-Za-z']+")
HEDGES = "may might could perhaps possibly generally typically often usually likely arguably somewhat relatively".split()


def features(text: str) -> list[float]:
    words = [w.lower() for w in WORD.findall(text)]
    n = max(1, len(words))
    sents = [s for s in SENT.split(text) if s.strip()]
    lens = [len(WORD.findall(s)) for s in sents] or [0]
    counts = {w: 0 for w in FUNCTION_WORDS}
    for w in words:
        if w in counts:
            counts[w] += 1
    f = [counts[w] / n for w in FUNCTION_WORDS]
    f += [
        sum(text.count(c) for c in ",") / n,
        sum(text.count(c) for c in ";:") / n,
        text.count("(") / n,
        text.count("—") / n + text.count(" - ") / n,
        text.count("?") / n,
        text.count("!") / n,
        sum(1 for w in words if "'" in w) / n,
        sum(1 for w in words if w in HEDGES) / n,
        len(set(words)) / n,
        float(np.mean(lens)),
        float(np.std(lens)),
        float(np.std(lens) / max(1e-6, np.mean(lens))),
        float(np.mean([len(w) for w in words])) if words else 0.0,
        sum(1 for w in words if len(w) > 6) / n,
        math.log1p(n),
    ]
    return f


def load(path: str, field: str) -> list[str]:
    return [json.loads(l)[field] for l in Path(path).read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--human", required=True)
    f.add_argument("--human-field", default="reference")
    f.add_argument("--machine", required=True)
    f.add_argument("--machine-field", default="text")
    f.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--texts", required=True)
    s.add_argument("--field", default="text")
    args = ap.parse_args()

    if args.cmd == "fit":
        h = [features(t) for t in load(args.human, args.human_field)]
        m = [features(t) for t in load(args.machine, args.machine_field)]
        x = np.array(h + m)
        y = np.array([0] * len(h) + [1] * len(m))
        mu, sd = x.mean(0), x.std(0) + 1e-9
        clf = LogisticRegression(max_iter=4000, C=0.5).fit((x - mu) / sd, y)
        Path(args.out).write_text(
            json.dumps(
                {
                    "kind": "stylometry-logreg",
                    "fitted_on": {"human": args.human, "machine": args.machine, "n_human": len(h), "n_machine": len(m)},
                    "mean": mu.tolist(),
                    "std": sd.tolist(),
                    "coef": clf.coef_[0].tolist(),
                    "intercept": float(clf.intercept_[0]),
                    "train_accuracy": float(clf.score((x - mu) / sd, y)),
                },
                indent=2,
            )
        )
        print(f"fitted on {len(h)} human and {len(m)} machine texts, train accuracy {clf.score((x - mu) / sd, y):.3f}")
    else:
        m = json.loads(Path(args.model).read_text())
        mu, sd, co, b = np.array(m["mean"]), np.array(m["std"]), np.array(m["coef"]), m["intercept"]
        for line in Path(args.texts).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            z = float((np.array(features(r[args.field])) - mu) / sd @ co + b)
            print(json.dumps({**{k: r[k] for k in ("id",) if k in r}, "style_logit": z, "style_p": 1 / (1 + math.exp(-z))}))


if __name__ == "__main__":
    main()
