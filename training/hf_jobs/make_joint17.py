#!/usr/bin/env python3
"""Round 17's corpus: round 16's, with generated essays beside the human ones and English
human cut back to round 12's size.

Round 16 added 3,000 human template essays with no generated essays at all, so the model
could learn that the register itself is human. This adds the generated essays that
`gen.py --mode mirror` wrote from those human essays (same topic and length), about half
from frontier models on the local subscriptions and half from the open models in
`configs/hf_models.txt`. Each keeps its human essay's group.

`train.py` pads every (language, label) cell up to the largest, and round 16 grew the
largest (English human) from 64,835 to 70,835, so every other cell was repeated about 9%
more. 6,000 English human rows from `forum` and `legal` (the two largest registers, whose
held-out rates are 0-1%) leave here, never round 16's added rows, so English human is
64,835 again.

Nothing that any held-out, calibration, validation or test set holds may enter: every added
text is checked against them by normalised text, as in make_joint16.py.

    uv run python hf_jobs/make_joint17.py --joint16 runs/v1/lang/joint16 \
        --gen runs/v1/gen/r17_essays_open.jsonl runs/v1/gen/r17_essays_frontier.jsonl \
        --out runs/v1/lang/joint17

See eval/PREREGISTERED_R17.md for the bars, written before this ran.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_joint16 import fingerprint  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint16", type=Path, required=True)
    ap.add_argument("--gen", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--drop", default="forum:3000,legal:3000", help="English human rows to remove, domain:count")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--dry-run", action="store_true", help="report counts and leaks, write nothing")
    args = ap.parse_args()

    held_files = ["runs/v1/heldout/test.jsonl", "runs/v1/heldout/test_attacked.jsonl", "runs/v1/casual/heldout/en.jsonl",
                  "runs/v1/calib/en.jsonl", str(args.joint16 / "val.jsonl"), str(args.joint16 / "test.jsonl")]
    held_files += glob.glob(str(args.root / "runs/v1/**/heldout/*.jsonl"), recursive=True)
    held_files += glob.glob(str(args.root.parent / "fixtures/levels*/*.jsonl"))
    held_fp = set()
    for f in sorted(set(held_files)):
        for line in open(f):
            if line.strip():
                held_fp.add(fingerprint(json.loads(line)["text"]))
    print(f"{len(held_fp)} held-out texts fingerprinted from {len(set(held_files))} files")

    rows = [json.loads(l) for l in open(args.joint16 / "train.jsonl") if l.strip()]
    essay_groups = {r["group"] for r in rows if r.get("domain") == "essay_template" and r["label"] == "human"}
    train_fp = {fingerprint(r["text"]) for r in rows}

    added, seen, why = [], set(), collections.Counter()
    for p in args.gen:
        for line in open(p):
            r = json.loads(line)
            fp = fingerprint(r["text"])
            if r.get("group") not in essay_groups:
                why["group not a round 16 essay"] += 1
            elif fp in held_fp:
                why["held out"] += 1
            elif fp in train_fp or fp in seen:
                why["duplicate"] += 1
            elif r.get("lang") != "en" or r.get("label") != "ai":
                why["not en/ai"] += 1
            else:
                seen.add(fp)
                r["id"] = "r17-" + r["id"]
                added.append(r)
    print(f"generated essays: {len(added)} added; refused {dict(why) or 'none'}")
    print("  by model:", dict(collections.Counter(r["model"] for r in added).most_common()))

    rng = random.Random(args.seed)
    drop_ids = set()
    for spec in args.drop.split(","):
        dom, n = spec.split(":")
        pool = [r["id"] for r in rows if r["lang"] == "en" and r["label"] == "human"
                and r.get("domain") == dom and not r["id"].startswith("r16-")]
        if len(pool) < int(n):
            raise SystemExit(f"{dom}: only {len(pool)} rows to drop from")
        drop_ids |= set(rng.sample(sorted(pool), int(n)))
    kept = [r for r in rows if r["id"] not in drop_ids]
    print(f"removed {len(rows) - len(kept)} English human rows ({args.drop})")

    out = kept + added
    cells = collections.Counter((r["lang"], r["label"]) for r in out)
    top = max(cells.values())
    steps = len(cells) * top * 2 // 32
    print(f"cells {len(cells)}, largest {cells.most_common(1)[0]}, en ai {cells[('en', 'ai')]}; "
          f"{steps:,} optimiser steps at 2 epochs, batch 32")
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("val.jsonl", "test.jsonl"):
        shutil.copyfile(args.joint16 / split, args.out / split)
    lines = [json.dumps(r, ensure_ascii=False) for r in out]
    rng.shuffle(lines)
    (args.out / "train.jsonl").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} rows -> {args.out / 'train.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
