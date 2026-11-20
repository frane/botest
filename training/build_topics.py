#!/usr/bin/env python3
"""Topics for the social and correspondence prompts, taken from real pre-2022 writing.

The social and mail modes ask a model to write about a topic in its own voice. The topics
have to come from somewhere real or the generated set is about whatever a prompt author
happened to think of, which is a different distribution from what people write about.
These are drawn from the casual human sets themselves: the opening clause of a dated
comment, which is a subject a person actually raised in that language before 2022.

The human text is never shown to the generator - only a short topic phrase - so the
generated side is not a rewrite of a human document, which is the whole point of these
modes.

    uv run training/build_topics.py --langs en,de,es,fr,it,nl,pl,pt,tr,id
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORD = re.compile(r"\w+", re.UNICODE)


def topic_of(text: str, max_words: int = 12) -> str | None:
    """A short subject phrase: the first clause, stripped of quoting and links."""
    t = re.sub(r"https?://\S+", " ", text)
    t = re.sub(r"&\s*gt\s*;|&\s*lt\s*;|>+", " ", t)
    t = " ".join(t.split())
    first = re.split(r"[.!?;]", t, maxsplit=1)[0].strip(" ,:-–—")
    words = WORD.findall(first)
    if not (4 <= len(words) <= max_words):
        return None
    return " ".join(first.split()[:max_words])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="en,de,es,fr,it,nl,pl,pt,tr,id")
    ap.add_argument("--per-lang", type=int, default=600)
    ap.add_argument("--seed", type=int, default=71)
    args = ap.parse_args()

    out = HERE / "runs/v1/topics"
    out.mkdir(parents=True, exist_ok=True)
    for lang in [l.strip() for l in args.langs.split(",") if l.strip()]:
        src = HERE / "runs/v1/casual" / f"{lang}.jsonl"
        if not src.exists():
            print(f"{lang}: no casual set yet", flush=True)
            continue
        rng = random.Random(args.seed)
        seen, rows = set(), []
        for line in src.read_text().splitlines():
            if not line.strip():
                continue
            t = topic_of(json.loads(line)["text"])
            if not t or t.lower() in seen:
                continue
            seen.add(t.lower())
            rows.append({"lang": lang, "topic": t, "words": len(WORD.findall(json.loads(line)["text"]))})
        rng.shuffle(rows)
        rows = rows[: args.per_lang]
        # Every topic carries the word count of the human comment it came from, so the
        # generated side inherits the human length distribution instead of a flat guess.
        (out / f"{lang}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{lang}: {len(rows)} topics", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
