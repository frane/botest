#!/usr/bin/env python3
"""Round 18's corpus: round 17's, with everyday email on both sides.

The corpus held no email. This adds the pre-2022 human emails chosen by
`build_email_r18.py` (train split of `eval/realuse/human_email.py`, domain `email`) and the
generated emails that `gen.py` wrote from them: `mirror` (label ai) and `polish` (label
polished, light/medium/heavy), from the open models and from the subscription CLIs. Each
generated row keeps its human email's group. Text is whitespace-collapsed like every other
row in the corpus, so line layout is no cue.

English human would grow past round 17's top cell, so as many English human rows as are
added leave from `forum` and `legal`, never a round 16-18 addition; the step count stays at
round 17's.

Nothing in any held-out, calibration, validation, test or fixture set may enter, and nothing
from `fixtures/realuse/` or `human_email_heldout.jsonl`: checked by normalised text.

    .venv/bin/python hf_jobs/make_joint18.py --joint17 runs/v1/lang/joint17 \
        --human runs/v1/gen/r18/human_email.jsonl --gen runs/v1/gen/r18/out_*.jsonl \
        --out runs/v1/lang/joint18

See eval/PREREGISTERED_R18.md for the bars, written before this ran.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "realuse"))
from mojibake import MARK, fix as fix_mojibake  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint17", type=Path, required=True)
    ap.add_argument("--human", type=Path, required=True)
    ap.add_argument("--gen", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--seed", type=int, default=18)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    held_files = ["runs/v1/heldout/test.jsonl", "runs/v1/heldout/test_attacked.jsonl", "runs/v1/casual/heldout/en.jsonl",
                  "runs/v1/calib/en.jsonl", str(args.joint17 / "val.jsonl"), str(args.joint17 / "test.jsonl"),
                  "runs/email/human_email_heldout.jsonl"]
    held_files += glob.glob(str(args.root / "runs/v1/**/heldout/*.jsonl"), recursive=True)
    held_files += glob.glob(str(args.root.parent / "fixtures/levels*/*.jsonl"))
    held_files += glob.glob(str(args.root.parent / "fixtures/realuse/*.jsonl"))
    held_fp = set()
    for f in sorted(set(held_files)):
        for line in open(f):
            if line.strip():
                held_fp.add(fingerprint(json.loads(line)["text"]))
    print(f"{len(held_fp)} held-out texts fingerprinted from {len(set(held_files))} files")

    rows = [json.loads(l) for l in open(args.joint17 / "train.jsonl") if l.strip()]
    train_fp = {fingerprint(r["text"]) for r in rows}
    seen, why, added = set(), collections.Counter(), []

    def take(r, kind):
        r["text"] = " ".join(r["text"].split())
        fp = fingerprint(r["text"])
        if fp in held_fp:
            why[kind + " held out"] += 1
        elif fp in train_fp or fp in seen:
            why[kind + " duplicate"] += 1
        else:
            seen.add(fp)
            r["id"] = "r18-" + r["id"]
            added.append(r)
            return True
        return False

    groups = set()
    for line in open(args.human):
        r = json.loads(line)
        r.setdefault("model", "")
        # Mail stored with the wrong charset reads as "napisaĹ(a)"; repaired, or dropped
        # when it cannot be, so broken characters are never a cue for human.
        text = fix_mojibake(r["text"])
        if text is None:
            why["human unrepairable charset"] += 1
            continue
        r["text"] = text
        if take(r, "human"):
            groups.add(r["group"])
    for p in args.gen:
        for line in open(p):
            r = json.loads(line)
            if r.get("group") not in groups:
                why["gen group not an added email"] += 1
            elif r.get("label") not in ("ai", "polished"):
                why["gen bad label"] += 1
            elif MARK.search(r.get("human_text", "")):
                why["gen polished from a broken-charset original"] += 1
            elif False:
                why["gen bad label"] += 1
            else:
                r["domain"] = "email"
                take(r, "gen")
    print(f"added {len(added)}; refused {dict(why) or 'none'}")
    print("  by lang/label:", dict(sorted(collections.Counter((r['lang'], r['label']) for r in added).items())))
    print("  frontier:", sum(':' in (r.get('model') or '') for r in added))

    n_en = sum(r["lang"] == "en" and r["label"] == "human" for r in added)
    rng = random.Random(args.seed)
    pool = {d: [r["id"] for r in rows if r["lang"] == "en" and r["label"] == "human" and r.get("domain") == d
                and not r["id"].startswith(("r16-", "r17-"))] for d in ("forum", "legal")}
    drop = set(rng.sample(sorted(pool["forum"]), n_en - n_en // 2)) | set(rng.sample(sorted(pool["legal"]), n_en // 2))
    kept = [r for r in rows if r["id"] not in drop]
    print(f"removed {len(rows) - len(kept)} English human rows (forum and legal)")

    out = kept + added
    cells = collections.Counter((r["lang"], r["label"]) for r in out)
    top = max(cells.values())
    print(f"cells {len(cells)}, largest {cells.most_common(1)[0]}; {len(cells) * top * 2 // 32:,} optimiser steps")
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("val.jsonl", "test.jsonl"):
        shutil.copyfile(args.joint17 / split, args.out / split)
    lines = [json.dumps(r, ensure_ascii=False) for r in out]
    rng.shuffle(lines)
    (args.out / "train.jsonl").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} rows -> {args.out / 'train.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
