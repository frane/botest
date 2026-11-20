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
        # The dump's first line names the model and calibration that produced it.
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if not r["score"]:
                continue  # a document the engine refused to judge
            r["score"] = float(r["score"])
            # Dumps written before the attacks column existed have no such key.
            r.setdefault("attacks", "")
            out.append(r)
        return out


def threshold_for_fpr(human: list[float], fpr: float) -> float:
    """The lowest threshold whose achieved false-positive rate is at most `fpr`.

    Ties decide this and getting it wrong does not look like an error. On the
    multilingual model 98.6% of Spanish human documents score exactly 0.000, so the
    score of the 95th-percentile human document IS 0.000, and a threshold of "at least
    0.000" flags every document that exists - a true-positive rate of 1.000 at a real
    false-positive rate of 1.000. So the threshold is chosen by what it achieves rather
    than by rank, and it sits strictly above a human score, because a threshold level
    with one lets that whole tied group through. This matches `tpr_at_fpr` in
    eval/src/main.rs; the two are the same measure and must not drift apart.
    """
    if not human:
        return 0.0
    n = len(human)
    for v in sorted(set(human)):
        if sum(1 for x in human if x > v) / n <= fpr:
            return v + 1e-9
    return max(human) + 1e-9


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

    # Per attack type, because the pooled number hides which attacks actually landed. In
    # the frozen English set 11.5% of documents come out byte-identical to the clean ones,
    # and it is not spread evenly: of the documents whose only attack is a synonym swap,
    # 80% are unchanged, because that word list is 33 English pairs. A row here with a TPR
    # equal to the clean one may mean the detector survived the attack, or may mean the
    # attack did nothing; `training/make_attacked_heldout.py` prints how many documents it
    # left untouched, and that count belongs beside this table.
    by_attack: dict[str, list[dict]] = {}
    for r in attacked:
        names = [a for a in (r.get("attacks") or "").split(";") if a]
        for a in names or ["(none)"]:
            by_attack.setdefault(a, []).append(r)
    if len(by_attack) > 1 or "(none)" not in by_attack:
        print("\nAttacked set by attack type. A document with two attacks is counted under both.\n")
        print("| attack | documents (generated / human) | TPR | FPR |")
        print("|---|---|---|---|")
        for a in sorted(by_attack):
            rs = by_attack[a]
            p, n = pos(rs), neg(rs)
            tpr = f"{rate(p, t):.3f}" if p else "n/a"
            fpr = f"{rate(n, t):.3f}" if n else "n/a"
            print(f"| {a} | {len(p)} / {len(n)} | {tpr} | {fpr} |")


if __name__ == "__main__":
    main()
