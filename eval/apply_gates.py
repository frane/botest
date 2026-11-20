#!/usr/bin/env python3
"""Turn the gate reports into the `calibrated` flags a build ships with.

A language ships as supported only if it passes its own gates on its own frozen
held-out set. That rule was being applied by hand, by editing calibration.json - which
is how a language that fails its document AUROC keeps a `calibrated: true` and starts
handing out levels. This reads the gate tables `botest-eval --gates` printed and writes
the flags from them, so the shipped file is derivable from the measurements and a
disagreement between the two is visible.

    eval/apply_gates.py eval/runs/r8 training/runs/v1/r8/model/calibration.json
    eval/apply_gates.py eval/runs/r8 .../calibration.json --write

Without --write it only prints what it would change. A language with no report is set
to false: not measured is not the same as measured and passing, and the second is the
only thing that may ship.

Needs no dependencies; it is stdlib on purpose so it runs in CI without an environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The report column that carries the decision, as botest-eval prints it.
SUPPORTED = "supported"


def gate_rows(report: Path) -> dict[str, dict[str, str]]:
    """The `## Gates` table of one report, keyed by language.

    The table is Markdown, so this looks for the header row rather than a line number:
    a section added above it must not shift what is read.
    """
    lines = report.read_text().splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("| lang | doc AUROC"))
    except StopIteration:
        return {}
    header = [c.strip() for c in lines[start].strip("|").split("|")]
    out: dict[str, dict[str, str]] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(header):
            continue
        row = dict(zip(header, cells))
        out[row["lang"]] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", type=Path, help="directory of <lang>.md gate reports")
    ap.add_argument("calibration", type=Path)
    ap.add_argument("--write", action="store_true", help="apply the flags instead of only printing them")
    args = ap.parse_args()

    # One language's report may carry rows for others (English is measured on the shared
    # set); the row for the language whose file it is, is the one that counts.
    verdicts: dict[str, dict[str, str]] = {}
    for report in sorted(args.reports.glob("*.md")):
        rows = gate_rows(report)
        if report.stem in rows:
            verdicts[report.stem] = rows[report.stem]
        elif len(rows) == 1:
            verdicts[next(iter(rows))] = next(iter(rows.values()))

    cal = json.loads(args.calibration.read_text())
    langs = cal.get("languages", {})
    if not langs:
        print(f"{args.calibration}: no languages", file=sys.stderr)
        return 1

    print(f"| lang | was | becomes | doc AUROC | TPR at 5% FPR | why |")
    print("|---|---|---|---|---|---|")
    changed = 0
    for lang in sorted(langs):
        was = bool(langs[lang].get("calibrated"))
        row = verdicts.get(lang)
        if row is None:
            now, why = False, "no gate report"
        else:
            now = row["verdict"] == SUPPORTED
            why = "passes every gate" if now else "fails a gate"
        auroc = row["doc AUROC (>= 0.93)"] if row else "n/a"
        tpr = row["TPR at 5% FPR"] if row else "n/a"
        print(f"| {lang} | {was} | {now} | {auroc} | {tpr} | {why} |")
        changed += was != now
        langs[lang]["calibrated"] = now

    supported = sorted(l for l, v in langs.items() if v.get("calibrated"))
    print(f"\nSupported after this: {', '.join(supported) if supported else 'none'}.")
    if not supported:
        print("No language passes. A build from this calibration gives no verdicts at all.", file=sys.stderr)

    if args.write:
        args.calibration.write_text(json.dumps(cal, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {args.calibration} ({changed} flag(s) changed)", file=sys.stderr)
    elif changed:
        print(f"{changed} flag(s) would change; pass --write to apply", file=sys.stderr)
    else:
        print("the calibration already matches the reports", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
