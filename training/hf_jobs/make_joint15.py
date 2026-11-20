#!/usr/bin/env python3
"""Round 15's corpus: round 12's corpus plus chunk-level supervision.

Round 12's `joint12` passes through unchanged - every row, same val and test bytes. Added
are the records from `botest_training.mixed_chunks`: same-subject generated passages of
2-8 sentences inside human documents and the reverse, and short single-label crops of
15-160 words. Built from training splits only; the builder refuses held-out paths.

    uv run python hf_jobs/make_joint15.py --joint12 runs/v1/lang/joint12 --out runs/v1/lang/joint15

See eval/PREREGISTERED_R15.md for the bars, written before this ran.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint12", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--seed", type=int, default=15)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("val.jsonl", "test.jsonl"):
        shutil.copyfile(args.joint12 / split, args.out / split)
    rows = (args.joint12 / "train.jsonl").read_text().splitlines()
    paths = sorted(glob.glob(str(args.root / "runs/v1/lang/*/mixed/chunks.jsonl")))
    paths += sorted(glob.glob(str(args.root / "runs/v1/mixed_chunks/*.jsonl")))
    added = [l for p in paths for l in Path(p).read_text().splitlines() if l.strip()]
    held = set()
    for split in ("val.jsonl", "test.jsonl"):
        held |= {json.loads(l)["group"] for l in (args.joint12 / split).read_text().splitlines() if l.strip()}
    leaked = sum(1 for l in added if json.loads(l)["group"] in held)
    if leaked:
        raise SystemExit(f"{leaked} chunk rows share a group with val/test")
    rows += added
    random.Random(args.seed).shuffle(rows)
    (args.out / "train.jsonl").write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - len(added)} round-12 rows + {len(added)} chunk rows -> {args.out / 'train.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
