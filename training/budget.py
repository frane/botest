# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The running total for the languages round, and the guard that stops it.

Estimates are estimates. The Spanish pilot came in 35% over its own, because the
models that think before answering bill the thinking as output and the estimator
counts only the answer. So the round is controlled by what has actually been spent,
recorded per language as it happens, and a language does not start if finishing it
would take the round past the ceiling.

    uv run budget.py show
    uv run budget.py check es 8          # exit 1 if 8 more USD would break the ceiling
    uv run budget.py add es mirror 4.88  # record a realised cost
    uv run budget.py sync                # rebuild the ledger from gen.py's own files

`gen.py` keeps a cumulative `<output>.spend` beside every file it writes, and a resumed
run reports the total for that file rather than what this invocation added. So an entry
here is keyed by language and stage and the newest value replaces the older one; adding
them up instead counted the Spanish pilot's resumed runs twice. `sync` rebuilds the
whole ledger from those files, which are the source of truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "runs/v1/lang/spend.json"
# USD. The remaining ceiling was about 110 EUR when the round was approved; this is
# the generation share of it, leaving room for one joint training round and a spare.
CEILING = 95.0


def load() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"entries": []}


def total(d: dict) -> float:
    return sum(e["usd"] for e in d["entries"])


def put(d: dict, lang: str, stage: str, usd: float) -> None:
    """Last value per (language, stage) wins: gen.py's figure is cumulative per file."""
    for e in d["entries"]:
        if e["lang"] == lang and e["stage"] == stage:
            e["usd"] = usd
            return
    d["entries"].append({"lang": lang, "stage": stage, "usd": usd})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    sub.add_parser("sync")
    c = sub.add_parser("check")
    c.add_argument("lang")
    c.add_argument("usd", type=float)
    a = sub.add_parser("add")
    a.add_argument("lang")
    a.add_argument("stage")
    a.add_argument("usd", type=float)
    args = ap.parse_args()

    d = load()
    spent = total(d)
    if args.cmd == "show":
        by: dict[str, float] = {}
        for e in d["entries"]:
            by[e["lang"]] = by.get(e["lang"], 0.0) + e["usd"]
        print(f"| language | USD |\n|---|---|")
        for lang, usd in sorted(by.items(), key=lambda kv: -kv[1]):
            print(f"| {lang} | {usd:.2f} |")
        print(f"| **total** | **{spent:.2f}** of {CEILING:.0f} |")
        return
    if args.cmd == "sync":
        fresh: dict = {"entries": []}
        for f in sorted((HERE / "runs/v1/lang").glob("*/**/*.jsonl.spend")):
            lang = f.relative_to(HERE / "runs/v1/lang").parts[0]
            stage = f.name.removesuffix(".jsonl.spend")
            if "heldout" in str(f.parent):
                stage = "heldout_" + stage
            put(fresh, lang, stage, round(float(f.read_text().strip() or 0), 2))
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        LEDGER.write_text(json.dumps(fresh, indent=1) + "\n")
        print(f"rebuilt from {len(fresh['entries'])} spend files; total {total(fresh):.2f}")
        return
    if args.cmd == "check":
        if spent + args.usd > CEILING:
            print(
                f"{args.lang} would take the round to {spent + args.usd:.2f} USD, past the "
                f"{CEILING:.0f} ceiling ({spent:.2f} spent). Drop a language or cut the counts "
                f"and say which, rather than going over.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        print(f"{spent:.2f} spent, {args.usd:.2f} planned, {CEILING - spent - args.usd:.2f} left")
        return
    put(d, args.lang, args.stage, args.usd)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(d, indent=1) + "\n")
    print(f"{args.lang} {args.stage} {args.usd:.2f}; round total {total(d):.2f} of {CEILING:.0f}")


if __name__ == "__main__":
    main()
