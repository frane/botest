#!/usr/bin/env python3
"""Round 16's corpus: round 12's corpus plus English human text in two registers it lacks.

Round 12's `joint12` passes through unchanged - every row, same val and test bytes. Added
are English human rows from arXiv abstracts up to 2021 (`arxiv_2021`) and template
student essays (`essay_mill`): the registers held-out English human text is most often
mistaken for generated in, and of which the round 12 training split holds none.

Nothing that any held-out, calibration, validation or test set holds may enter. Both
sources mint ids from what they draw, so exclusion is by normalised text, and an essay is
dropped whole when any of its paragraphs is held out anywhere.

    uv run python hf_jobs/make_joint16.py --joint12 runs/v1/lang/joint12 --out runs/v1/lang/joint16

See eval/PREREGISTERED_R16.md for the bars, written before this ran.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def fingerprint(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text).strip().lower().encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint12", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--per-source", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=16)
    args = ap.parse_args()
    from botest_training import sources as S

    held_files = ["runs/v1/heldout/test.jsonl", "runs/v1/heldout/test_attacked.jsonl", "runs/v1/casual/heldout/en.jsonl",
                  "runs/v1/calib/en.jsonl", str(args.joint12 / "val.jsonl"), str(args.joint12 / "test.jsonl")]
    held_files += glob.glob(str(args.root / "runs/v1/**/heldout/*.jsonl"), recursive=True)
    held_files += glob.glob(str(args.root.parent / "fixtures/levels*/*.jsonl"))
    held_fp, held_groups = set(), set()
    for f in sorted(set(held_files)):
        for line in open(args.root / f if not Path(f).is_absolute() else f):
            if line.strip():
                r = json.loads(line)
                held_fp.add(fingerprint(r["text"]))
                if r.get("group"):
                    held_groups.add(r["group"])
    print(f"{len(held_fp)} held-out texts fingerprinted from {len(set(held_files))} files")

    train_fp = {fingerprint(json.loads(l)["text"]) for l in open(args.joint12 / "train.jsonl") if l.strip()}
    added, dropped = [], collections.Counter()
    for name, fn in (("arxiv_2021", S.arxiv_2021), ("essay_mill", S.essay_mill)):
        by_group = collections.defaultdict(list)
        for r in fn(args.per_source * 3, args.seed):
            by_group[r["group"]].append(r)
        n = 0
        for g, rows in by_group.items():
            if any(fingerprint(r["text"]) in held_fp for r in rows) or g in held_groups:
                dropped[name] += 1
                continue
            rows = [r for r in rows if fingerprint(r["text"]) not in train_fp]
            for r in rows:
                r["group"] = "r16-" + r["group"]
                r["id"] = "r16-" + r["id"]
            take = rows[: args.per_source - n]
            added += take
            n += len(take)
            if n >= args.per_source:
                break
        print(f"{name}: {n} rows added, {dropped[name]} groups dropped as held out")
        if n < args.per_source:
            raise SystemExit(f"{name}: only {n} rows after exclusion")
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("val.jsonl", "test.jsonl"):
        shutil.copyfile(args.joint12 / split, args.out / split)
    rows = (args.joint12 / "train.jsonl").read_text().splitlines()
    rows += [json.dumps(r, ensure_ascii=False) for r in added]
    random.Random(args.seed).shuffle(rows)
    (args.out / "train.jsonl").write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - len(added)} round-12 rows + {len(added)} English human rows -> {args.out / 'train.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
