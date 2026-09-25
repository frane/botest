# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""True-positive rate at a fixed false-positive rate, from botest-eval --dump files.

The operating point is chosen on the CLEAN human held-out rows and then applied
unchanged to the attacked set, which is the only way the two numbers compare: a
detector that survives an attack by becoming more eager is not more robust.

    uv run eval/tpr_at_fpr.py --clean runs/r5_clean.csv --attacked runs/r5_attacked.csv --fpr 0.05

Prints one Markdown table. Every number comes from the two CSV files named on the
command line, and nothing is hidden: the threshold itself is printed too.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def rows(path: Path) -> list[dict]:
    with path.open() as f:
        out = []
        for r in csv.DictReader(f):
            if not r["score"]:
                continue  # a document the engine refused to judge
            r["score"] = float(r["score"])
            out.append(r)
        return out


def threshold_for_fpr(human: list[float], fpr: float) -> float:
    """The lowest threshold whose false-positive rate is at most `fpr`.

    Ties matter here: with many identical scores the achieved rate can be below the
    target, so the achieved rate is reported next to the threshold.
    """
    s = sorted(human, reverse=True)
    k = int(len(s) * fpr)
    if k <= 0:
        return s[0] + 1e-9 if s else 0.0
    return s[k - 1] + 1e-9


def rate(scores: list[float], t: float) -> float:
    return sum(1 for x in scores if x >= t) / max(len(scores), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True, type=Path)
    ap.add_argument("--attacked", required=True, type=Path)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    clean, attacked = rows(args.clean), rows(args.attacked)
    pos = lambda rs: [r["score"] for r in rs if r["label"] != "human"]  # noqa: E731
    neg = lambda rs: [r["score"] for r in rs if r["label"] == "human"]  # noqa: E731

    t = threshold_for_fpr(neg(clean), args.fpr)
    name = args.label or args.clean.stem
    print(f"threshold at {args.fpr:.0%} false positives on clean human text: {t:.6f}\n")
    print("| set | documents (generated / human) | TPR | FPR |")
    print("|---|---|---|---|")
    for title, rs in (("clean", clean), ("attacked", attacked)):
        p, n = pos(rs), neg(rs)
        print(f"| {name} {title} | {len(p)} / {len(n)} | {rate(p, t):.3f} | {rate(n, t):.3f} |")


if __name__ == "__main__":
    main()
