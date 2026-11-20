# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Turn the detector score files into the comparison table.

Reads `scores_*.json` written by compare.py and this project's own dumps from
`eval/runs/<round>/clean.csv`, and prints one table with the same measures for all of
them: document AUROC, the true-positive rate at the operating point that gives 5% false
positives on human text, and - the point of the exercise - whether the detector can say
*where* in a spliced document the provenance changes.

    uv run eval/detectors/analyse.py --ours eval/runs/r5/clean.csv > eval/detectors/RESULTS.md

No product names: each detector is named by its method and its Hugging Face path.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SPLICE = REPO / "fixtures/splice/en.jsonl"


def auroc(pos: list[float], neg: list[float]) -> float:
    """Rank-based, ties counted as half, so identical scores cannot flatter anyone."""
    xs = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank, i, total = {}, 0, 0.0
    while i < len(xs):
        j = i
        while j < len(xs) and xs[j][0] == xs[i][0]:
            j += 1
        r = (i + j - 1) / 2 + 1
        for k in range(i, j):
            rank[k] = r
        i = j
    total = sum(rank[k] for k, (_, y) in enumerate(xs) if y == 1)
    n_p, n_n = len(pos), len(neg)
    return (total - n_p * (n_p + 1) / 2) / (n_p * n_n) if n_p and n_n else float("nan")


def tpr_at(pos: list[float], neg: list[float], fpr: float = 0.05) -> tuple[float, float]:
    s = sorted(neg, reverse=True)
    k = int(len(s) * fpr)
    t = s[k - 1] + 1e-12 if k else s[0] + 1e-12
    return sum(1 for x in pos if x >= t) / max(len(pos), 1), t


def localisation(splice_rows: list[dict], scored: list[dict]) -> tuple[float, float]:
    """Sentence AUROC inside spliced documents, and how often the inserted run is the
    highest-scoring run of the document. A document classifier run once per sentence can
    do this; the question is how well."""
    truth = {json.loads(l)["id"]: json.loads(l) for l in SPLICE.open()}
    pos, neg, stood_out, total = [], [], 0, 0
    for doc in scored:
        t = truth.get(doc["id"])
        if not t:
            continue
        spans = [tuple(x) for x in t["ai_spans"]]
        inserted = [tuple(x) for x in t["inserted_spans"]]
        best, best_inserted = None, False
        for s in doc["sentences"]:
            mid = (s["start"] + s["end"]) / 2
            is_ai = any(a <= mid < b for a, b in spans)
            (pos if is_ai else neg).append(s["score"])
            if best is None or s["score"] > best:
                best = s["score"]
                best_inserted = any(a <= mid < b for a, b in inserted)
        total += 1
        stood_out += best_inserted
    return auroc(pos, neg), stood_out / max(total, 1)


def ours_localisation(md: Path) -> tuple[str, str]:
    """The sentence AUROC and both splice directions from the round's own tables."""
    auroc_cell, stood = "-", "-"
    if not md.exists():
        return auroc_cell, stood
    lines = md.read_text().splitlines()
    for i, line in enumerate(lines):
        header = lines[i - 2] if i >= 2 else ""
        if line.startswith("| en |") and "localisation AUROC" in header:
            auroc_cell = line.split("|")[2].strip().split()[0]
        if line.startswith("| en | ai_in_human") or line.startswith("| en | human_in_ai"):
            share = line.split("|")[4].strip().split()[0]
            stood = share if stood == "-" else f"{stood} / {share}"
    return auroc_cell, stood


def ours(path: Path) -> tuple[list[float], list[float]]:
    pos, neg = [], []
    with path.open() as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if not r["score"]:
                continue
            (neg if r["label"] == "human" else pos).append(float(r["score"]))
    return pos, neg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", type=Path, required=True, help="eval/runs/<round>/clean.csv")
    ap.add_argument("--ours-name", default="this project")
    ap.add_argument("--scores", nargs="*", type=Path, default=sorted(HERE.glob("scores_*.json")))
    args = ap.parse_args()

    print("# Open detectors on the same data\n")
    print(
        "Every detector below is run on this project's frozen held-out set and its splice\n"
        "fixtures, with the same measures. Detectors are named by method and Hugging Face\n"
        "path. The held-out set was built for this project, so it is our set and not a\n"
        "neutral benchmark: it holds generator families none of these detectors chose.\n"
    )
    print("| detector | document AUROC | TPR at 5% FPR | sentence AUROC in spliced text | inserted run stands out |")
    print("|---|---|---|---|---|")

    pos, neg = ours(args.ours)
    t, _ = tpr_at(pos, neg)
    sa, stands = ours_localisation(args.ours.with_name("clean.md"))
    print(f"| {args.ours_name} | {auroc(pos, neg):.3f} | {t:.3f} | {sa} | {stands} |")

    polished_rows = []
    for path in args.scores:
        d = json.loads(path.read_text())
        docs = d["documents"]
        # Our own dump holds human and generated rows only, so the open detectors are
        # measured on the same two labels; the polished rows get their own line below.
        p = [x["score"] for x in docs if x["label"] == "ai"]
        n = [x["score"] for x in docs if x["label"] == "human"]
        tp, t = tpr_at(p, n)
        sa, stands = localisation([], d.get("splice", []))
        name = f"{d['detector']} ({Path(d['path']).name if '/' in d['path'] and d['path'].startswith('/') else d['path']})"
        print(f"| {name} | {auroc(p, n):.3f} | {tp:.3f} | {sa:.3f} | {stands:.0%} |")
        pol = [x["score"] for x in docs if x["label"] == "polished"]
        if pol:
            polished_rows.append((name, sum(1 for x in pol if x >= t) / len(pol), len(pol)))

    if polished_rows:
        print("\nHuman text a model revised, at each detector's own 5% operating point:\n")
        print("| detector | polished documents caught |")
        print("|---|---|")
        for name, share, n in polished_rows:
            print(f"| {name} | {share:.1%} of {n} |")


if __name__ == "__main__":
    main()
