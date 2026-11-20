#!/usr/bin/env python3
"""Set each language's level thresholds from what the shipped scorer actually produces.

The thresholds in a calibration decide one thing the product promises: at most 5% of
human documents reach `moderate` or `heavy`. `calibrate.py` chose them by maximising
level accuracy, which never knew that promise existed, and the result was wrong in both
directions - round 9 flagged 6.1% of English human technical prose and failed its gate,
while Polish flagged one human document in a thousand and left twelve points of recall
unclaimed.

This fits them on the **validation** split, scored through the same Rust path that will
run them, so the operating point is chosen on the code that uses it and on data the gates
are not measured on. Choosing it on the held-out set would be fitting to the test.

    # 1. score the validation humans with the round's model
    ./target/release/botest-eval --model-dir <model> --calibration <model>/calibration.json \
        --data training/runs/v1/chat/val_human_sample.jsonl --dump val_human.csv > /dev/null
    # 2. fit
    uv run training/fit_thresholds.py val_human.csv <model>/calibration.json --write

Without --write it prints the change and touches nothing.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", type=Path, help="botest-eval --dump of human VALIDATION documents")
    ap.add_argument("calibration", type=Path)
    ap.add_argument("--budget", type=float, default=0.05, help="share of human documents that may reach moderate")
    ap.add_argument("--min-domain", type=int, default=25, help="domains smaller than this are pooled, not decisive")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    # Per (language, domain), because the bar is per domain and never averaged - the
    # domain table in every report says so in those words. Fitting to the pooled rate
    # buries a domain that is already over: English validation pooled to 4.7% while its
    # expository rows sat at 9.7%, and the held-out technical rows, which are the same
    # kind of formal prose with 1,500 documents instead of 93, came out at 13.5%.
    scores: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(l for l in args.dump.open() if not l.startswith("#")):
        if r.get("score") and r.get("label") == "human":
            scores[r["lang"]][r.get("domain", "unknown")].append(float(r["score"]))

    cal = json.loads(args.calibration.read_text())
    print("| lang | human docs | moderate was | moderate now | worst domain at it | light | heavy |")
    print("|---|---|---|---|---|---|---|")
    changed = 0
    for lang in sorted(cal.get("languages", {})):
        # Domains with too few documents to estimate a rate are pooled into the rest
        # rather than allowed to decide the threshold on a handful of rows.
        per_domain = {d: sorted(v) for d, v in scores.get(lang, {}).items() if len(v) >= args.min_domain}
        small = [x for d, v in scores.get(lang, {}).items() if len(v) < args.min_domain for x in v]
        if small:
            per_domain.setdefault("other", []).extend(small)
            per_domain["other"].sort()
        s = sorted(x for v in per_domain.values() for x in v)
        entry = cal["languages"][lang]
        was = entry["thresholds"]["moderate"]
        if len(s) < 50:
            print(f"| {lang} | {len(s)} | {was:.3f} | unchanged | - | - | too few to fit |")
            continue
        # The LOWEST threshold whose flagged share is within budget, which is the one that
        # spends the whole budget and so claims the most recall. Taking the (1-budget)
        # quantile and then stepping to the next distinct value is not the same thing and
        # is badly wrong when scores pile up: 95% of Japanese human documents score exactly
        # 0.000 and the next distinct value is 0.999, so that rule set Japanese to 0.999
        # and would have marked nothing at all. Walk the distinct values instead, the same
        # way tpr_at_fpr does in eval/src/main.rs, and sit just above the one that clears.
        STEP = 0.0005  # half the precision the scores are reported at
        moderate = round(float(s[-1]) + STEP, 4)
        for v in sorted(set(s)):
            # Every domain has to clear the budget at this threshold, not their average.
            if all(sum(1 for x in vv if x > v) / len(vv) <= args.budget for vv in per_domain.values()):
                moderate = round(float(v) + STEP, 4)
                break
        flagged = max(sum(1 for x in vv if x >= moderate) / len(vv) for vv in per_domain.values())
        # light sits below moderate, heavy above, keeping the shape the fit produced.
        span = max(entry["thresholds"]["heavy"] - entry["thresholds"]["light"], 0.05)
        light = round(max(moderate - span / 2, 1e-4), 4)
        heavy = round(min(moderate + span / 2, 0.999), 4)
        print(f"| {lang} | {len(s)} | {was:.3f} | {moderate:.4f} | {flagged:.1%} | {light:.4f} | {heavy:.4f} |")
        changed += abs(moderate - was) > 1e-6
        entry["thresholds"] = {"light": light, "moderate": moderate, "heavy": heavy}

    note = (
        "Thresholds fitted by fit_thresholds.py on human validation documents scored "
        f"through the Rust path, to hold at most {args.budget:.0%} of human documents at "
        "moderate or heavy. Not fitted on any held-out set."
    )
    cal["note"] = (cal.get("note", "") + " " + note).strip()
    if args.write:
        args.calibration.write_text(json.dumps(cal, indent=2, ensure_ascii=False) + "\n")
        print(f"\nwrote {args.calibration} ({changed} language(s) changed)", file=sys.stderr)
    else:
        print(f"\n{changed} language(s) would change; pass --write", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
