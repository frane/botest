# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The n-grams that separate generated from human text in our own training data.

This is a research artefact, not part of the detector. The rule layer's word lists come
from published work (see DEPENDENCIES.md); this script asks a narrower question: in the
data this project collected, which short phrases are over-represented in generated text?

    uv run research/antislop/ngrams.py --data training/runs/v1/data_round5/train.jsonl \
        --lang en --n 3 --top 60 > research/antislop/ngrams.md

Method: count n-grams in human and generated documents separately, keep those that
appear in at least `--min-docs` documents of either side, and rank by the log-odds
ratio with add-k smoothing. Document frequency, not token frequency, so one verbose
document cannot invent a phrase.

What it must not become: a list to filter generated text against, or a target to write
away from. Both would be the humanizer this project refuses to build. It is published
so that a reader can see what the data contains.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def ngrams(text: str, n: int) -> set[str]:
    words = [w.lower() for w in WORD.findall(text)]
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--limit", type=int, default=40000, help="documents per side")
    ap.add_argument("--min-docs", type=int, default=25)
    ap.add_argument("--k", type=float, default=0.5, help="add-k smoothing")
    args = ap.parse_args()

    human, ai = Counter(), Counter()
    n_h = n_a = 0
    with args.data.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("lang") != args.lang:
                continue
            if r["label"] == "human" and n_h < args.limit:
                human.update(ngrams(r["text"], args.n))
                n_h += 1
            elif r["label"] == "ai" and n_a < args.limit:
                ai.update(ngrams(r["text"], args.n))
                n_a += 1
            if n_h >= args.limit and n_a >= args.limit:
                break

    rows = []
    for gram, c_a in ai.items():
        c_h = human.get(gram, 0)
        if max(c_a, c_h) < args.min_docs:
            continue
        p_a = (c_a + args.k) / (n_a + 2 * args.k)
        p_h = (c_h + args.k) / (n_h + 2 * args.k)
        rows.append((math.log(p_a / p_h), gram, c_a, c_h))
    rows.sort(reverse=True)

    print(f"# Over-represented {args.n}-grams in generated text ({args.lang})\n")
    print(
        f"From `{args.data}`: {n_a} generated and {n_h} human documents, document frequency, "
        f"add-{args.k} smoothing, phrases in at least {args.min_docs} documents of one side.\n"
    )
    print("This is a description of the data, not a filter and not a target. Writing away")
    print("from this list is what a humanizer does, and this project does not build one.\n")
    print("| phrase | generated docs | human docs | log odds |")
    print("|---|---|---|---|")
    disguised = []
    for score, gram, c_a, c_h in rows[: args.top]:
        mixed = any(ord(c) > 127 for c in gram) and any(c.isascii() and c.isalpha() for c in gram)
        if mixed:
            disguised.append(gram)
        print(f"| {gram}{' [*]' if mixed else ''} | {c_a} | {c_h} | {score:+.2f} |")
    if disguised:
        print(
            f"\n[*] {len(disguised)} of these mix scripts: they are ordinary phrases with Latin letters "
            "swapped for lookalikes from another alphabet, which is how the adversarial rows in the "
            "training data are built. They read as normal words and are not. The detector normalises "
            "them away before scoring; they show up here because this script does not."
        )


if __name__ == "__main__":
    main()
