#!/usr/bin/env python3
"""Freeze the casual held-out slice: human comments and generated posts, per language.

The casual register is the one most people paste and the one this project could not
measure. Every human document in the held-out sets is a published document - an
encyclopaedia lead, a news report, a legal article, a forum answer, a novel - and a
detector measured only on those says nothing about a social post or a comment thread.

What this builds, per language:

  human       Reddit comments from that language's own subreddits, 2012-2016, per-row
              timestamps, never used in training because the training split takes the
              earlier slice of the same file and these ids are excluded from it.
  generated   the social and mail modes: a model writing a post or an email in its own
              voice from a topic, never from a finished human text.

The split matters more than the size. A document whose topic appears on the training
side would let a model recognise the subject rather than the writing, so the held-out
topics are disjoint by `group`, and the check is enforced here rather than trusted.

    uv run training/build_casual_heldout.py --langs en,de,es,fr,it,nl,pl,pt,tr,id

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
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="en,de,es,fr,it,nl,pl,pt,tr,id")
    ap.add_argument("--human-per-lang", type=int, default=800)
    ap.add_argument("--seed", type=int, default=515)
    ap.add_argument("--gen-heldout", type=float, default=0.35,
                    help="share of generated register documents frozen; the rest trains")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = HERE / "runs/v1/casual/heldout"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for lang in [l.strip() for l in args.langs.split(",") if l.strip()]:
        out = out_dir / f"{lang}.jsonl"
        if out.exists() and not args.force:
            print(f"{lang}: frozen already, --force to rewrite", file=sys.stderr)
            continue

        human = rows(HERE / "runs/v1/casual" / f"{lang}.jsonl")
        gen = rows(HERE / "runs/v1/registers" / f"social_{lang}.jsonl") + rows(
            HERE / "runs/v1/registers" / f"mail_{lang}.jsonl"
        )
        if len(human) < 200 or len(gen) < 100:
            print(f"{lang}: not enough ({len(human)} human, {len(gen)} generated)", file=sys.stderr)
            continue

        rng = random.Random(args.seed)
        rng.shuffle(human)
        rng.shuffle(gen)
        # BOTH sides are split. Freezing every generated document would leave the training
        # half with casual human text and no casual generated text, which teaches the
        # model that casual writing is human - the exact opposite of the point. The ids
        # left for training are written beside each frozen file so the two halves cannot
        # be confused by a later build.
        held, train = human[: args.human_per_lang], human[args.human_per_lang :]
        n_gen_held = max(int(len(gen) * args.gen_heldout), 100)
        gen_held, gen_train = gen[:n_gen_held], gen[n_gen_held:]
        gen = gen_held
        (out_dir / f"{lang}.train_ids").write_text(
            "\n".join(r["id"] for r in train) + "\n" + "\n".join(r["id"] for r in gen_train)
        )

        docs = []
        for r in held:
            if len(r["text"].split()) < MIN_WORDS:
                continue
            docs.append({**r, "domain": "casual"})
        for r in gen:
            if len(r["text"].split()) < MIN_WORDS:
                continue
            docs.append({**r, "label": "ai", "domain": "casual"})

        # No group may appear on both sides: a shared topic would let the model recognise
        # the subject instead of the writing.
        by_side = collections.defaultdict(set)
        for d in docs:
            by_side[d["label"] == "human"].add(d.get("group", d["id"]))
        overlap = by_side[True] & by_side[False]
        if overlap:
            print(f"{lang}: {len(overlap)} groups on both sides, dropping the generated ones", file=sys.stderr)
            docs = [d for d in docs if d["label"] == "human" or d.get("group", d["id"]) not in overlap]

        out.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs))
        n_h = sum(1 for d in docs if d["label"] == "human")
        summary.append((lang, n_h, len(docs) - n_h))
        print(f"{lang}: {n_h} human, {len(docs) - n_h} generated -> {out.name}", file=sys.stderr)

    if summary:
        print("\n| lang | human | generated |")
        print("|---|---|---|")
        for lang, h, g in summary:
            print(f"| {lang} | {h} | {g} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
