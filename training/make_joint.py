#!/usr/bin/env python3
"""Assemble the joint multilingual training set from the per-language builds.

Round 8's training set was built by a shell one-liner that lived in a terminal and
nowhere else. That is a set nobody can rebuild, which makes every number measured on
the model it produced unreproducible in the one way that matters most.

The recipe: for each split, the English round-5 corpus (which also carries German)
followed by each language's own `data/<split>.jsonl`. Nothing is resampled or
reweighted, and no attacked copies are written - surface attacks are applied inside the
trainer (`--attack-prob`), so they belong to the run, not to the data.

    uv run make_joint.py --langs de,es,fr,ja,pt,ru --out runs/v1/lang/joint
    uv run make_joint.py --langs de,es,fr,ja,pt,ru,zh,it,nl,pl,tr,id --dry

`--dry` prints the composition table and writes nothing.

What this must never do is put a frozen held-out row into a training split. It reads
only `lang/<lang>/data/`, never `lang/<lang>/heldout/`, and it refuses to run if asked
for a held-out directory.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from botest_training.sources import split_of  # noqa: E402

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")
# English and German come from the round-5 corpus; the per-language builds add the rest.
BASE = "runs/v1/data_round5"


def rows(path: Path):
    with path.open() as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{i}: {e}") from e


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", required=True, help="comma-separated, the per-language builds to fold in")
    ap.add_argument("--base", default=BASE, help=f"corpus contributing English (default {BASE})")
    ap.add_argument("--out", default="runs/v1/lang/joint")
    ap.add_argument(
        "--extra",
        default="",
        help="comma-separated jsonl files of generated or register text the per-language "
        "builds do not produce. Their rows carry their own `group`, so they are split by "
        "the same deterministic group hash as everything else and the cross-split leak "
        "check still applies to them.",
    )
    ap.add_argument("--dry", action="store_true", help="print the composition and write nothing")
    ap.add_argument(
        "--dedupe",
        action="store_true",
        help="drop a row whose id was already written to this split. Off by default so that "
        "round 8's set stays reproducible: the German rows overlap between the round-5 corpus "
        "and the German build, 33 of them, and removing them would change what that model saw.",
    )
    args = ap.parse_args()

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    base = HERE / args.base
    out = HERE / args.out
    if "heldout" in str(out) or any("heldout" in l for l in langs):
        print("refusing: the frozen held-out sets are not training data", file=sys.stderr)
        return 1

    extra = [HERE / x.strip() for x in args.extra.split(",") if x.strip()]
    for p in extra:
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 1
        if "heldout" in str(p):
            print(f"refusing: {p} is a held-out set, not training data", file=sys.stderr)
            return 1

    # Extras used to go to the training split only, and that one word cost every round
    # its calibration. `calibrate.py` picks thresholds that catch as much generated text
    # as the false-positive budget allows - but it fits on the validation split, and with
    # the generated rows all in training, validation was 97% human: round 12 saw 1,438
    # generated documents against 43,680 human ones, German saw none at all. With nothing
    # to catch, the fit had nothing to spend its budget on and settled on thresholds that
    # flagged 0.0-1.4% of human validation text against a 5% bar, which cost 3-21 points
    # of recall per language on the frozen sets. Extras are now split by the same group
    # hash as every other row, so a tenth of them reach validation and calibration can
    # see both sides of the question it is asked.
    extra_set = set(extra)
    sources: dict[str, list[Path]] = {}
    for split in SPLITS:
        paths = [base / f"{split}.jsonl"] + extra
        for lang in langs:
            p = HERE / "runs/v1/lang" / lang / "data" / f"{split}.jsonl"
            if not p.exists():
                print(f"{lang}: no {split} split at {p}", file=sys.stderr)
                continue
            paths.append(p)
        missing = [p for p in paths if not p.exists()]
        if missing:
            print(f"missing: {', '.join(str(p) for p in missing)}", file=sys.stderr)
            return 1
        sources[split] = paths

    # Every id any frozen set holds. Refusing to *read* a held-out directory is not the
    # same as keeping held-out rows out of training, and the difference was 32,195
    # documents: the per-language builds put the same encyclopaedia articles in both
    # `data/` and `heldout/`, so 35-60% of every non-English held-out human side had
    # been trained on. Measured on round 10, false positives ran 0.00-0.29% on the rows
    # it had seen against 0.95-4.10% on the rest - the model essentially never flags a
    # document it was trained on, so every per-language false-positive figure this
    # project published was about half the truth. English was the one language with a
    # clean held-out set, which is why it alone looked like the weakest.
    frozen: set[str] = set()
    for pattern in ("runs/v1/lang/*/heldout/*.jsonl", "runs/v1/heldout/*.jsonl",
                    "runs/v1/casual/heldout/*.jsonl", "runs/v1/registers11/heldout/*.jsonl",
                    # Per-model-family held-out sets. Added when the Claude-only sets
                    # showed the published "frontier recall" was one family's number:
                    # these are GPT, Gemini and Grok rewrites of the same frozen human
                    # sources, and they are measuring instruments, never training rows.
                    "runs/v1/frontier_fam/heldout/*.jsonl",
                    "runs/v1/frontier11/claude_*_heldout.jsonl"):
        for p in HERE.glob(pattern):
            for line in p.read_text().splitlines():
                if line.strip():
                    try:
                        frozen.add(json.loads(line)["id"])
                    except (ValueError, KeyError):
                        pass
    print(f"{len(frozen)} frozen ids; training rows matching one are dropped", file=sys.stderr)

    # Count while copying, so the table describes what was actually written.
    counts: dict[str, collections.Counter] = {s: collections.Counter() for s in SPLITS}
    seen_ids: dict[str, set[str]] = {s: set() for s in SPLITS}
    dupes = 0
    leaked = 0
    if not args.dry:
        out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        handle = None if args.dry else (out / f"{split}.jsonl").open("w")
        try:
            for p in sources[split]:
                for r in rows(p):
                    # An extra file is read once per split and each row goes to the split
                    # its group hashes to, the same rule `build.py` uses for everything
                    # else. Reading the file three times and keeping a third of it each
                    # pass is wasteful and exact; partitioning it once would mean holding
                    # the whole corpus in memory.
                    if p in extra_set and split_of(str(r.get("group", r.get("id", "")))) != split:
                        continue
                    rid = r.get("id")
                    # The training split never contains a frozen row. The other splits
                    # are left alone: val and test are not what the gates measure.
                    if split == "train" and rid and rid in frozen:
                        leaked += 1
                        continue
                    counts[split][(r.get("lang", "?"), r.get("label", "?"))] += 1
                    repeat = bool(rid) and rid in seen_ids[split]
                    if repeat:
                        dupes += 1
                    if rid:
                        seen_ids[split].add(rid)
                    if repeat and args.dedupe:
                        counts[split][(r.get("lang", "?"), r.get("label", "?"))] -= 1
                        continue
                    if handle:
                        handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        finally:
            if handle:
                handle.close()

    # A document in two splits is a leak, and a silent one: the model would be scored on
    # text it trained on.
    across = (seen_ids["train"] & seen_ids["val"]) | (seen_ids["train"] & seen_ids["test"])
    labels = ["human", "ai", "polished", "mixed"]
    all_langs = sorted({l for c in counts.values() for (l, _) in c})
    print("| language | " + " | ".join(f"{s} {lab}" for s in ("train",) for lab in labels) + " | val | test |")
    print("|---|" + "---|" * (len(labels) + 2))
    for lang in all_langs:
        cells = [str(counts["train"][(lang, lab)]) for lab in labels]
        v = sum(n for (l, _), n in counts["val"].items() if l == lang)
        t = sum(n for (l, _), n in counts["test"].items() if l == lang)
        print(f"| {lang} | " + " | ".join(cells) + f" | {v} | {t} |")
    tot = {s: sum(counts[s].values()) for s in SPLITS}
    print(f"| **total** | " + " | ".join(
        str(sum(n for (_, lab2), n in counts["train"].items() if lab2 == lab)) for lab in labels
    ) + f" | {tot['val']} | {tot['test']} |")
    print(f"\ntrain {tot['train']}, val {tot['val']}, test {tot['test']} rows.")
    if dupes:
        what = "dropped" if args.dedupe else "kept; pass --dedupe to drop them"
        print(f"{dupes} duplicate id(s) within a split, {what}.", file=sys.stderr)
    if leaked:
        print(f"{leaked} training row(s) dropped for appearing in a frozen held-out set.",
              file=sys.stderr)
    if across:
        print(f"LEAK: {len(across)} id(s) appear in train and in val or test", file=sys.stderr)
        return 1
    if args.dry:
        print("dry run: nothing written", file=sys.stderr)
    else:
        print(f"wrote {out}/{{train,val,test}}.jsonl", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
