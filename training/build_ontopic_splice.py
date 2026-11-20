#!/usr/bin/env python3
"""Splice fixtures where the inserted text is about the SAME THING as its host.

The existing fixtures in `fixtures/splice` insert a passage drawn at random from
another document of the same *domain* - mixed.py line `pool = by_domain.get(...)`,
then `rng.choice(pool)`. Domain is "literary" or "essay", not a subject, so one English
fixture drops a Gatsby party scene into a Victorian essay on maternal love. Measured
across all 67 English fixtures, the inserted text shares a median of **2% of its
content words** with the host, and every single document is under 20%.

A detector scores well on that by noticing the subject changed. It needs no sense of
how generated text is written. The 96-100% localisation figure is real and it answers
a question nobody asks: on a genuinely co-written document - one topic throughout,
a person and a model working the same sentences - the same model's sentence scores
rank no better than a coin flip.

So this builds the other fixture. For every held-out `polished` row there is a `human`
row with the same `group`: the model was given that exact document and rewrote it.
Substituting a run of the polished sentences back into the human text produces a
document where provenance changes mid-paragraph and *nothing else does* - same subject,
same facts, same order, same length. The only available signal is the writing.

    uv run training/build_ontopic_splice.py \
        --heldout training/runs/v1/heldout/test.jsonl --lang en \
        --out fixtures/splice_ontopic/en.jsonl

This is a harder task than the old fixtures and it is meant to be. If sentence AUROC
collapses here, sentence-level marking does not work on the documents people actually
paste, whatever the old number says.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

SENT = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def sentences(text: str) -> list[str]:
    return [s for s in SENT.split(text.strip()) if s.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--min-sentences", type=int, default=4)
    ap.add_argument("--max-count-drift", type=int, default=0,
                    help="allowed difference in sentence count; 0 keeps only exact alignments")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.heldout.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("lang", args.lang) == args.lang]
    human = {r["group"]: r for r in rows if r.get("label") == "human" and r.get("group")}
    polished = collections.defaultdict(list)
    for r in rows:
        if r.get("label") == "polished" and r.get("group") in human:
            polished[r["group"]].append(r)

    rng = random.Random(args.seed)
    out, skipped = [], collections.Counter()
    for group in sorted(polished):
        h, p = human[group], rng.choice(polished[group])
        hs, ps = sentences(h["text"]), sentences(p["text"])
        if len(hs) < args.min_sentences:
            skipped["host too short"] += 1
            continue
        # Alignment is by index, so a different sentence count means the pairing is a
        # guess. Substituting a misaligned sentence would change the subject after all,
        # which is the exact flaw being removed - so drop it rather than approximate.
        if abs(len(hs) - len(ps)) > args.max_count_drift:
            skipped["sentence counts differ"] += 1
            continue
        n = min(len(hs), len(ps))
        take = rng.randint(1, min(3, n - 1))
        at = rng.randrange(0, n - take + 1)
        merged = hs[:at] + ps[at : at + take] + hs[at + take :]
        text = " ".join(merged)
        pos = len(" ".join(hs[:at])) + (1 if at else 0)
        spans = []
        for s in ps[at : at + take]:
            spans.append([pos, pos + len(s)])
            pos += len(s) + 1
        if text[spans[0][0] : spans[0][1]] != ps[at]:
            skipped["span did not slice back"] += 1
            continue
        # How much the model actually changed. A pass that rewrote nothing gives a
        # fixture with no signal to find, and counting those separately keeps them from
        # being read as detector failures.
        changed = sum(1 for i in range(at, at + take) if hs[i].strip() != ps[i].strip())
        out.append({
            "id": "ont-" + hashlib.sha1((group + text[:120]).encode()).hexdigest()[:16],
            "group": group,
            "lang": args.lang,
            "label": "mixed",
            "domain": h.get("domain", "unknown"),
            "source": "ontopic/" + str(h.get("source", "")).split("/")[0],
            "model": p.get("model", ""),
            "text": text,
            "ai_spans": spans,
            "inserted_spans": [],
            "inserted_sentences": take,
            "sentences_actually_changed": changed,
            "direction": "polished_in_human",
        })
        if args.limit and len(out) >= args.limit:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    unchanged = sum(1 for r in out if r["sentences_actually_changed"] == 0)
    print(f"{args.lang}: {len(out)} documents -> {args.out}")
    print(f"  identical after the rewrite (no signal to find): {unchanged}")
    for k, v in skipped.most_common():
        print(f"  skipped, {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
