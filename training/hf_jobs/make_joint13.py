#!/usr/bin/env python3
"""Round 13's corpus: round 12's own corpus with the sentence supervision swapped.

Round 13 tests one hypothesis - that localisation is weak because the sentence-level
labels in training come from splices whose inserted sentences are about a different
subject. Testing it needs everything else to stay put, so this does not rebuild the
corpus from the configs. It reads round 12's `joint12/train.jsonl` and changes only the
rows labelled `mixed`:

  * `mixed/*` and `mixed_rev/*` rows, the random-topic splices, are cut to KEEP_SPLICED
    and KEEP_REV per language. Cut rather than removed: topic shift is a real signal and
    bar 4 of the pre-registration says the easy fixture must not collapse.
  * the on-topic corpus from `botest_training.mixed_ontopic` is appended. Those documents
    substitute a run of a model's rewrite back into the human document it rewrote, so the
    subject, the facts and the order are identical and only the writing changes.

Every other row - human, ai, polished, every language including the four that are trained
but not shipped - passes through untouched, in its original order. `val.jsonl` and
`test.jsonl` are not touched at all.

    uv run python hf_jobs/make_joint13.py --joint12 <dir> --out runs/v1/lang/joint13

See eval/PREREGISTERED_R13.md for the bars, which were written before this ran.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import shutil
from pathlib import Path

KEEP_SPLICED = 1000
KEEP_REV = 600


def ontopic_rows(root: Path) -> list[dict]:
    """Every on-topic document built for this repository, from both layouts."""
    out: list[dict] = []
    paths = sorted(glob.glob(str(root / "runs/v1/lang/*/mixed/ontopic.jsonl")))
    paths += sorted(glob.glob(str(root / "runs/v1/mixed_ontopic/*.jsonl")))
    for p in paths:
        for line in open(p):
            out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint12", type=Path, required=True, help="directory holding round 12's train/val/test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."), help="training/ root holding the built on-topic corpus")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    # The splits that are not changing are copied, not regenerated, so that they are the
    # same bytes round 12 was measured on.
    for split in ("val.jsonl", "test.jsonl"):
        src = args.joint12 / split
        if src.exists():
            shutil.copyfile(src, args.out / split)
            print(f"copied {split} unchanged")

    kept: list[dict] = []
    spliced: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    before = collections.Counter()
    for line in (args.joint12 / "train.jsonl").open():
        d = json.loads(line)
        before[d.get("label")] += 1
        if d.get("label") != "mixed":
            kept.append(d)
            continue
        src = str(d.get("source", ""))
        kind = "rev" if src.startswith("mixed_rev") else "fwd"
        spliced[(d.get("lang", "?"), kind)].append(d)

    cut: list[dict] = []
    per_lang = collections.Counter()
    for (lang, kind), rows in sorted(spliced.items()):
        want = KEEP_REV if kind == "rev" else KEEP_SPLICED
        rng.shuffle(rows)
        take = rows[:want]
        cut.extend(take)
        per_lang[lang] += len(take)

    added = ontopic_rows(args.root)
    added_by_lang = collections.Counter(r.get("lang") for r in added)

    rows = kept + cut + added
    with (args.out / "train.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    after = collections.Counter(r.get("label") for r in rows)
    print()
    print(f"round 12 train rows: {sum(before.values())}  {dict(before)}")
    print(f"round 13 train rows: {sum(after.values())}  {dict(after)}")
    print()
    print(f"random-topic splices kept: {sum(per_lang.values())} ({dict(sorted(per_lang.items()))})")
    print(f"on-topic documents added: {len(added)} ({dict(sorted(added_by_lang.items()))})")
    untouched = sum(v for k, v in before.items() if k != "mixed")
    print(f"rows passed through untouched: {untouched}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
