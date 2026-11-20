#!/usr/bin/env python3
"""Freeze the round 11 register slice, stratified by style.

Round 11 added a style axis: half of each generation run keeps the model's default
voice and the rest carries one of seven directives. The reason was a specific failure.
A German enquiry to a fence contractor, 59% questions, written on the ordinary
instruction "simple German for a Polish non-native speaker", scored 0.00 in rounds 9
and 10 alike - because every generated email in the corpus up to round 10 was a model
making statements. Median question density of generated German mail was 0%; exactly
0.2% of it was more than half questions.

So the held-out slice has to be stratified. Freezing 35% at random would put whatever
number of enquiry documents chance allowed into the test set, and the bar that matters
- enquiry recall at or above 0.80, registered in eval/PREREGISTERED_R11.md before this
data existed - would rest on a sample nobody chose. Each style is split separately.

This set is **generated only**. The registered bar for it is recall, which needs no
human side; false positives keep being measured per domain on the human held-out sets
that already exist, which is where that bar has always lived. Inventing a human
"enquiry" side out of Reddit comments would compare a model asking for a quote against
a person discussing television, and that is the confound that made the casual gate
unusable - human comments against model-written posts, two genres, 0.0% false positives
and 1.00 recall that meant nothing.

    uv run training/build_register_heldout.py --langs en,de,es,fr,it,nl,pl,pt,tr

Refuses to overwrite: a frozen set is frozen.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_WORDS = 25


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _trained_ids() -> set[str]:
    """Every id any previous round's training split contains.

    Called once per run, before the per-language loop: the joint corpora are a few
    hundred megabytes and reading them once per language turned a two-second script
    into a two-minute one.
    """
    out: set[str] = set()
    # Previous training splits only. Collisions with the *frozen* sets are resolved the
    # other way round, by dropping the older row from training - see the note in
    # build_extras(). Excluding them here instead cut the frozen set by two thirds and
    # the enquiry slice from 126 documents to 44, because round 11 reuses round 10's
    # topics and five of its models, so every `default` row with a matching model
    # collides. The scarce side is the test set; the plentiful side is training.
    sources = list((HERE / "runs/v1/lang").glob("joint*/train.jsonl"))
    for p in sorted(sources):
        for line in p.read_text().splitlines():
            if line.strip():
                try:
                    out.add(json.loads(line)["id"])
                except (ValueError, KeyError):
                    pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="en,de,es,fr,it,nl,pl,pt,tr")
    ap.add_argument("--src", default="runs/v1/registers11")
    ap.add_argument("--out-dir", default="runs/v1/registers11/heldout")
    ap.add_argument("--heldout-share", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=1109)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = HERE / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    # Once, not per language: the joint corpora are hundreds of megabytes.
    trained = _trained_ids()
    print(f"{len(trained)} ids in previous training splits, excluded from the freeze", file=sys.stderr)
    summary = []
    for lang in [l.strip() for l in args.langs.split(",") if l.strip()]:
        out = out_dir / f"{lang}.jsonl"
        if out.exists() and not args.force:
            print(f"{lang}: frozen already, --force to rewrite", file=sys.stderr)
            continue
        # Every file for this language: the mixed run's social and mail, plus any
        # targeted top-up (enq_*). The mixed run left 25-34 enquiry documents per
        # language and the registered bar for that register is recall >= 0.80 - on
        # thirty documents the interval is roughly +-0.14, which cannot fail and so
        # is not a test. The top-up is what makes the bar mean something.
        gen = [r for p in sorted((HERE / args.src).glob(f"*_{lang}.jsonl")) for r in rows(p)]
        gen = [r for r in gen if len(r["text"].split()) >= MIN_WORDS]

        # An id is sha1(model + prompt), so it names a *request*, not a document. Two
        # consequences, both of which bit on the first attempt at this file:
        #
        #  - the same (prompt, model) pair generated twice - once in the mixed run,
        #    once in the enquiry top-up - carries one id across two different texts,
        #    and a random split put 15 of them on both sides at once.
        #  - round 11's `default` prompts are byte-identical to round 10's, so 408 of
        #    these ids already exist in joint10's training split. Freezing those would
        #    put rows the previous round trained on into the set used to judge the next.
        #
        # Deduplicate, then drop anything already trained on. Both are cheap; neither
        # is visible without checking, which is why the check runs here rather than
        # being left to whoever builds the corpus later.
        seen: set[str] = set()
        unique = []
        for r in gen:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            unique.append(r)
        dupes = len(gen) - len(unique)
        gen = [r for r in unique if r["id"] not in trained]
        if dupes or len(unique) - len(gen):
            print(f"{lang}: dropped {dupes} duplicate id(s), "
                  f"{len(unique) - len(gen)} already in a training split", file=sys.stderr)
        if len(gen) < 200:
            print(f"{lang}: only {len(gen)} documents, skipped", file=sys.stderr)
            continue

        by_style: dict[str, list[dict]] = collections.defaultdict(list)
        for r in gen:
            by_style[r.get("style", "default")].append(r)

        rng = random.Random(args.seed)
        held, train = [], []
        for style in sorted(by_style):
            pool = by_style[style][:]
            rng.shuffle(pool)
            k = max(int(len(pool) * args.heldout_share), 1)
            held += pool[:k]
            train += pool[k:]

        # The ids left for training are written beside the frozen file so a later build
        # cannot confuse the two halves, the same discipline build_casual_heldout.py
        # uses. The check that it held is make_joint.py's, not this script's promise.
        (out_dir / f"{lang}.train_ids").write_text("\n".join(r["id"] for r in train) + "\n")
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held))

        per = collections.Counter(r.get("style", "default") for r in held)
        summary.append((lang, len(held), len(train), per.get("enquiry", 0)))
        print(f"{lang}: {len(held)} frozen ({per.get('enquiry', 0)} enquiry), {len(train)} left to train",
              file=sys.stderr)

    if summary:
        print("\n| lang | frozen | of which enquiry | left for training |")
        print("|---|---|---|---|")
        for lang, h, t, e in summary:
            print(f"| {lang} | {h} | {e} | {t} |")
        thin = [l for l, _, _, e in summary if e < 25]
        if thin:
            print(f"\nFewer than 25 enquiry documents frozen in: {', '.join(thin)}. A recall "
                  "figure on that few is not worth quoting; report the count beside it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
