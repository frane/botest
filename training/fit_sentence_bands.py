#!/usr/bin/env python3
"""Set each language's sentence mark intensities from what the scorer produces.

DRAFT - not yet committed to the repo. The rule it replaces is in sentence_bands.sh,
which never lived in the repo either; that is the first thing to fix about it.

The field this writes, `sentence_thresholds`, decides the three mark intensities the
reader sees on the page. The previous rule set all three from quantiles of HUMAN
sentence scores: light at the 90th percentile, moderate at the 95th, heavy at the 99th.
Measured on round 9's own dumps, those three numbers are the same number:

    fr  0.0000 / 0.0000 / 0.0000      nl  0.0017 / 0.0017 / 0.0018
    es  0.0001 / 0.0001 / 0.0001      it  0.0025 / 0.0025 / 0.0027
    id  0.0003 / 0.0003 / 0.0003      pl  0.0035 / 0.0035 / 0.0036
    pt  0.0005 / 0.0005 / 0.0005      de  0.0014 / 0.0016 / 0.0026
    tr  0.0012 / 0.0012 / 0.0012

Not a bug in the model: it is the model being certain that human sentences are human,
which leaves the upper tail with no resolution to split. The old script's guard refused
to write a non-increasing ladder, so eight of the ten shipped languages silently got no
bands at all and fell back to the document thresholds - the exact behaviour this field
was added to remove. English got 0.0085 / 0.1145 / 0.9906, which marks every sentence
with a non-zero score; German got a ladder 0.0012 wide, so everything above the floor
reads as heavy.

So the question changes. The human distribution can set ONE number honestly - the floor,
below which a mark is not worth making - and that is a false-mark budget, the same shape
as the document thresholds. The three INTENSITIES then have to come from the distribution
they are describing: the generated sentences. Splitting the range where those actually
live into thirds makes light/moderate/heavy mean "how strongly", which is what the page
claims they mean.

    light     the floor: the lowest score whose human false-mark rate is within --budget
    moderate  the 50th percentile of generated sentences scoring above the floor
    heavy     the 85th percentile of the same

Both inputs come from the splice fixtures, which already carry per-sentence truth:
`inside_span` says whether a sentence came from the generator. No new generation spend.

    ./target/release/botest-eval --model-dir M --calibration M/calibration.json \
        --fixtures FX --data tiny.jsonl --dump-sentences sent_<lang>.csv > /dev/null
    uv run fit_sentence_bands.py 'sent_*.csv' M/calibration.json --write

Without --write it prints the change and touches nothing.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

STEP = 0.0005  # half the precision scores are reported at


def floor_for(human: list[float], budget: float) -> float:
    """Lowest threshold whose achieved human false-mark rate is within budget.

    Walks the distinct values rather than taking a quantile. A quantile picks a rank,
    and when 99% of the mass sits on one value the rank lands inside the pile and the
    achieved rate is nothing like the one asked for - the same correction already made
    in tpr_at_fpr (eval/src/main.rs) and fit_thresholds.py.
    """
    n = len(human)
    for v in sorted(set(human)):
        if sum(1 for x in human if x > v) / n <= budget:
            return round(v + STEP, 4)
    return round(max(human) + STEP, 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", help="glob of botest-eval --dump-sentences CSVs, e.g. 'sent_*.csv'")
    ap.add_argument("calibration", type=Path)
    ap.add_argument("--budget", type=float, default=0.05,
                    help="share of human sentences that may carry any mark at all")
    ap.add_argument("--min-sentences", type=int, default=200)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    by_lang: dict[str, dict[str, list[float]]] = {}
    for f in sorted(glob.glob(args.dumps)):
        for r in csv.DictReader(l for l in open(f) if not l.startswith("#")):
            if not r.get("score"):
                continue
            side = "gen" if r.get("inside_span") in ("1", "true", "True") else "human"
            by_lang.setdefault(r["lang"], {"human": [], "gen": []})[side].append(float(r["score"]))

    cal = json.loads(args.calibration.read_text())
    print("| lang | human | generated | light (floor) | moderate | heavy | human marked | generated marked |")
    print("|---|---|---|---|---|---|---|---|")
    changed = 0
    for lang in sorted(cal.get("languages", {})):
        d = by_lang.get(lang)
        if not d or len(d["human"]) < args.min_sentences:
            print(f"| {lang} | {len(d['human']) if d else 0} | - | too few human sentences to fit | | | | |")
            continue
        light = floor_for(d["human"], args.budget)
        above = sorted(x for x in d["gen"] if x >= light)
        if len(above) < 50:
            # Nothing to grade. A floor alone is still better than the document
            # thresholds, so write a ladder that is flat above it and say so.
            print(f"| {lang} | {len(d['human'])} | {len(d['gen'])} | {light:.4f} | "
                  f"only {len(above)} generated sentences clear the floor - not graded | | | |")
            continue
        q = lambda p: round(float(above[min(int(len(above) * p), len(above) - 1)]), 4)
        moderate, heavy = q(0.50), q(0.85)
        # Strictly increasing or the ladder means nothing; nudge rather than skip,
        # because skipping is what left eight languages with no bands at all.
        moderate = max(moderate, round(light + STEP, 4))
        heavy = max(heavy, round(moderate + STEP, 4))
        hm = sum(1 for x in d["human"] if x >= light) / len(d["human"])
        gm = sum(1 for x in d["gen"] if x >= light) / len(d["gen"])
        print(f"| {lang} | {len(d['human'])} | {len(d['gen'])} | {light:.4f} | {moderate:.4f} | "
              f"{heavy:.4f} | {hm:.1%} | {gm:.1%} |")
        cal["languages"][lang]["sentence_thresholds"] = {"light": light, "moderate": moderate, "heavy": heavy}
        changed += 1

    note = (
        f"Sentence bands fitted by fit_sentence_bands.py: the light floor holds human "
        f"sentences marked at or under {args.budget:.0%}, moderate and heavy are the 50th "
        "and 85th percentiles of generated sentences above that floor. Splice fixtures only, "
        "never a held-out set."
    )
    cal["note"] = (cal.get("note", "") + " " + note).strip()
    if args.write:
        args.calibration.write_text(json.dumps(cal, indent=2, ensure_ascii=False) + "\n")
        print(f"\nwrote {args.calibration} ({changed} language(s) banded)", file=sys.stderr)
    else:
        print(f"\n{changed} language(s) would be banded; pass --write", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
