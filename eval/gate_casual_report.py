#!/usr/bin/env python3
"""Read the casual-register dumps and say, per language, whether the two bars are met.

    python3 eval/gate_casual_report.py eval/runs/r10/casual <calibration.json>

The bars were registered before the register corpus was generated:

    casual human false positives   <= 5% per language
    social generated caught        >= 0.80 per language

A document counts as marked when its score reaches that language's `moderate`
threshold, which is the level at which the product tells a reader something was found.
Both rates are computed against the shipped thresholds rather than a rank, because a
threshold chosen by rank is not the one the product applies.

`mail` is reported beside `social` and is not a bar. The registered bar names social;
mail is printed because the one real-world miss this project has on record - a short
German enquiry about a fence, scored 0.00 by rounds 9 and 10 alike - is mail, and a
number nobody committed to is still worth looking at.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HUMAN_FP_BAR = 0.05
SOCIAL_TPR_BAR = 0.80


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    d, cal_path = Path(sys.argv[1]), Path(sys.argv[2])
    cal = json.loads(cal_path.read_text())

    print("# Casual register\n")
    print("Frozen held-out sets in `training/runs/v1/casual/heldout`, never trained on. "
          "A document is marked when it reaches that language's `moderate` threshold.\n")
    print("| lang | threshold | human | marked | bar 5% | social | caught | bar 0.80 | mail | caught |")
    print("|---|---|---|---|---|---|---|---|---|---|")

    fails: list[str] = []
    seen = 0
    for f in sorted(d.glob("*.csv")):
        lang = f.stem
        entry = cal.get("languages", {}).get(lang)
        if entry is None:
            continue
        thr = entry["thresholds"]["moderate"]
        human: list[float] = []
        social: list[float] = []
        mail: list[float] = []
        unclaimed: list[str] = []
        for r in csv.DictReader(l for l in f.open() if not l.startswith("#")):
            if not r.get("score"):
                continue
            s = float(r["score"])
            if r.get("label") == "human":
                human.append(s)
            # The dump carries no `source`, so the generated halves are told apart by
            # the id prefix the generator writes. A row that matches neither is counted
            # in no bar rather than silently folded into social.
            elif r["id"].startswith("gen-social-"):
                social.append(s)
            elif r["id"].startswith("gen-mail-"):
                mail.append(s)
            else:
                unclaimed.append(r["id"])
        if not human:
            continue
        seen += 1
        # A generated row that matches neither prefix is counted in no bar, which would
        # quietly shrink the denominator. Say so rather than let the table look clean.
        if unclaimed:
            print(f"| {lang} | **{len(unclaimed)} generated row(s) matched no mode prefix "
                  f"(e.g. {unclaimed[0]}) and are in no bar** | | | | | | | | |")
        fp = sum(1 for x in human if x >= thr) / len(human)
        st = sum(1 for x in social if x >= thr) / len(social) if social else None
        mt = sum(1 for x in mail if x >= thr) / len(mail) if mail else None
        fp_ok = "pass" if fp <= HUMAN_FP_BAR else "**FAIL**"
        st_ok = "-" if st is None else ("pass" if st >= SOCIAL_TPR_BAR else "**FAIL**")
        if fp > HUMAN_FP_BAR:
            fails.append(f"{lang} human false positives {fp:.1%}")
        if st is not None and st < SOCIAL_TPR_BAR:
            fails.append(f"{lang} social caught {st:.2f}")
        print(f"| {lang} | {thr:.4f} | {len(human)} | {fp:.1%} | {fp_ok} | {len(social)} | "
              f"{'-' if st is None else f'{st:.2f}'} | {st_ok} | {len(mail)} | "
              f"{'-' if mt is None else f'{mt:.2f}'} |")

    missing = sorted(set(cal.get("languages", {})) - {f.stem for f in d.glob("*.csv")})
    print(f"\n{seen} language(s) measured.")
    if missing:
        print(f"\nNo casual held-out set, so not measured here: {', '.join(missing)}. "
              "The casual corpus was built for the Latin-script languages; this is an "
              "absence of data, not a result.")
    print("\n## Verdict\n")
    if fails:
        print("**Not met.** " + "; ".join(fails))
    else:
        print(f"**Met** in all {seen} measured languages: human false positives at or under "
              f"{HUMAN_FP_BAR:.0%} and social generated caught at or above {SOCIAL_TPR_BAR:.2f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
