#!/usr/bin/env python3
"""A human pool to fit English thresholds on, in the registers the gate measures.

The operating point has to be chosen on human text that looks like the human text it
will be judged on. For eight of the nine shipping languages that already holds: every
human document in their frozen held-out sets comes from a source family that also
appears in the validation split, so a threshold fitted on validation lands where it was
aimed - measured 4.6-5.2% false positives against a 5% target, on data the fit never saw.

English is the exception, and badly. Its gate pool is three sources - Stack Exchange
posts, arXiv abstracts and essay-mill student essays - and **none of them** appears in
the validation split, which is legal text, Wikipedia leads and literary prose. Fitting
on that and measuring on the gate moved English false positives from 4.75% to 18.92%:
nearly one human document in five, against a published 5% bar. The threshold was not
wrong about validation. Validation was the wrong question.

So this draws a fresh pool from the gate's own three sources and excludes anything the
frozen set already holds. The repository already works this way for forums -
`HELDOUT_SE_SITES` reserves five Stack Exchange sites so training can draw from the
others - and this is the same idea applied to calibration instead of training.

Exclusion is by normalised text, not only by id. Two of the three sources mint ids from
a shuffle position (`essay-{i}-{j}`), so the same essay drawn under a different seed
arrives with a different id, and an id-only check would wave it through.

    uv run training/build_calibration_pool.py --out runs/v1/calib/en.jsonl --limit 1200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

#: The gate's English human registers, and the function that draws each one.
SOURCES = {
    "technical": "arxiv_2021",
    "forum": "stackexchange_pre2022",
    "essay_template": "essay_mill",
}

#: Every frozen English set. A document in any of them cannot be in the fitting pool.
FROZEN = [
    "runs/v1/heldout/test.jsonl",
    "runs/v1/heldout/test_attacked.jsonl",
    "runs/v1/casual/heldout/en.jsonl",
]


def fingerprint(text: str) -> str:
    """Case- and whitespace-insensitive, so a reflowed copy is still the same document."""
    return hashlib.sha1(re.sub(r"\s+", " ", text).strip().lower().encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=1200, help="documents in total, split evenly per register")
    ap.add_argument("--seed", type=int, default=4242, help="not the seed the frozen set was drawn with")
    ap.add_argument("--root", default=str(Path(__file__).parent))
    args = ap.parse_args()

    root = Path(args.root)
    from botest_training import sources as S

    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    for rel in FROZEN:
        p = root / rel
        if not p.exists():
            print(f"missing frozen set {p}, refusing to guess", file=sys.stderr)
            return 1
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            seen_ids.add(str(r.get("id")))
            seen_text.add(fingerprint(r.get("text", "")))
    print(f"{len(seen_ids)} frozen ids, {len(seen_text)} frozen texts", file=sys.stderr)

    per = max(1, args.limit // len(SOURCES))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    dropped = Counter()
    for domain, fn_name in SOURCES.items():
        fn = getattr(S, fn_name)
        got = 0
        # Ask for several times the target: most of what comes back is already frozen.
        for rec in fn(per * 8, args.seed):
            if got >= per:
                break
            fp = fingerprint(rec["text"])
            if str(rec["id"]) in seen_ids or fp in seen_text:
                dropped[domain] += 1
                continue
            seen_ids.add(str(rec["id"]))
            seen_text.add(fp)
            rec["split"] = "calibration"
            kept.append(rec)
            got += 1
        print(f"{domain}: kept {got}, dropped {dropped[domain]} already frozen", file=sys.stderr)

    with out.open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(kept)} documents to {out}")
    print("This is a fitting pool, not a held-out set: thresholds are chosen on it and "
          "then measured on the frozen sets, which it shares no document with.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
