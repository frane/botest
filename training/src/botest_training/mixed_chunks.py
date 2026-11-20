#!/usr/bin/env python3
"""Chunk-level supervision: passages, not sentences, and short pieces scored on their own.

Rounds 13 and 14 taught the head single sentences: one to three generated sentences
spliced into a human text, or a run of a model's rewrite put back into the original.
Neither moved localisation. What the marking is meant to find in real co-written text is
a passage - a model drafted the background paragraph, the person wrote the argument - and
the model has never been shown that. Two measurements on round 12 point here:

  * an inserted generated passage of ~60 words, cut out and scored on its own, separates
    from equally long human runs of the same document at AUROC 0.93; scored inside the
    document it reaches 0.86. Context is hurting, not helping.
  * scored on their own, paragraphs of a real article land at either ~0.01 or ~0.98, and
    the 0.98 ones are the short ones. Short text has almost never been in training on its
    own, so the head has no calibrated answer for it.

This builds two record kinds from the training split's aligned groups (a human document
and model documents written from the same prompt, so the same subject):

  * `mixed` passages: a run of 2-8 consecutive sentences from a same-group generated
    document inserted into the human one at a sentence boundary, sometimes as its own
    paragraph; one or two passages per document; and the reverse direction, a human
    passage inside a generated host. Same record shape as `mixed.py`.
  * crops: a contiguous run of sentences, 15-160 words, cut from a human or a generated
    document and kept with that document's label, so short text is seen on its own.

    uv run python -m botest_training.mixed_chunks --data runs/v1/lang/de/data/train.jsonl \
        --lang de --out runs/v1/lang/de/mixed/chunks.jsonl

Refuses any path containing `heldout`, `test` or `val`: the fixtures that measure this
are built from held-out groups.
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


def rid(prefix: str, text: str) -> str:
    return prefix + hashlib.sha1(text.encode()).hexdigest()[:16]


def splice(rng: random.Random, host: list[str], passages: list[list[str]]) -> tuple[str, list[list[int]]]:
    """Insert passages into host at distinct sentence boundaries; return text and spans."""
    cuts = sorted(rng.sample(range(1, len(host)), k=min(len(passages), len(host) - 1)))
    parts: list[tuple[str, bool]] = []
    prev = 0
    for c, p in zip(cuts, passages):
        parts += [(s, False) for s in host[prev:c]]
        parts.append((" ".join(p), True))
        prev = c
    parts += [(s, False) for s in host[prev:]]
    text, spans = "", []
    for i, (s, ins) in enumerate(parts):
        if i:
            # An inserted passage or the text after it starts a paragraph a third of the time.
            brk = (ins or parts[i - 1][1]) and rng.random() < 1 / 3
            text += "\n\n" if brk else " "
        if ins:
            spans.append([len(text), len(text) + len(s)])
        text += s
    return text, spans


def crop(rng: random.Random, sents: list[str], lo: int, hi: int) -> str | None:
    target = rng.randint(lo, hi)
    start = rng.randrange(0, len(sents))
    out: list[str] = []
    for s in sents[start:]:
        out.append(s)
        if len(" ".join(out).split()) >= target:
            break
    text = " ".join(out)
    n = len(text.split())
    return text if lo <= n <= hi * 1.3 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="a training split JSONL holding paired human and ai rows")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--per-pair", type=int, default=4, help="passage documents per aligned pair, both directions")
    ap.add_argument("--crops", type=int, default=6000, help="short crops per label")
    ap.add_argument("--seed", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    low = args.data.lower()
    if any(w in low for w in ("heldout", "test", "val")):
        raise SystemExit(f"refusing {args.data}: held-out, test and validation splits must not feed training")

    rng = random.Random(args.seed)
    human: dict[str, dict] = {}
    ai: dict[str, list[dict]] = collections.defaultdict(list)
    all_h: list[dict] = []
    all_a: list[dict] = []
    for line in open(args.data):
        r = json.loads(line)
        if r.get("lang", args.lang) != args.lang:
            continue
        if r["label"] == "human":
            human.setdefault(r["group"], r)
            all_h.append(r)
        elif r["label"] == "ai":
            ai[r["group"]].append(r)
            all_a.append(r)

    out: list[dict] = []
    pairs = sorted(g for g in ai if g in human)
    for g in pairs:
        h = human[g]
        hs = sentences(h["text"])
        for n in range(args.per_pair):
            a = rng.choice(ai[g])
            gs = sentences(a["text"])
            reverse = n % 2 == 1
            host, donor = (gs, hs) if reverse else (hs, gs)
            if len(host) < 4 or len(donor) < 2:
                continue
            k_pass = 2 if rng.random() < 0.3 and len(host) >= 8 else 1
            passages = []
            for _ in range(k_pass):
                take = rng.randint(2, min(8, len(donor)))
                o = rng.randrange(0, len(donor) - take + 1)
                passages.append(donor[o : o + take])
            text, spans = splice(rng, host, passages)
            if reverse:
                # The generated host is the ai part: everything outside the human passages.
                inv, pos = [], 0
                for s, e in spans:
                    if s > pos:
                        inv.append([pos, s])
                    pos = e
                if pos < len(text):
                    inv.append([pos, len(text)])
                spans = [[s, e] for s, e in inv if text[s:e].strip()]
            out.append(
                {
                    "id": rid("chunk-", text[:300]),
                    "group": g,
                    "lang": args.lang,
                    "label": "mixed",
                    "domain": h.get("domain"),
                    "source": ("chunks_rev/" if reverse else "chunks/") + str(h.get("source", "")).split("/")[0],
                    "model": a.get("model", ""),
                    "text": text,
                    "ai_spans": spans,
                    "ai_words": sum(len(text[s:e].split()) for s, e in spans),
                    "direction": "human_in_ai" if reverse else "ai_in_human",
                }
            )
    n_mixed = len(out)

    for label, pool in (("human", all_h), ("ai", all_a)):
        made, tries = 0, 0
        while made < args.crops and tries < args.crops * 5 and pool:
            tries += 1
            r = rng.choice(pool)
            ss = sentences(r["text"])
            if len(ss) < 2:
                continue
            t = crop(rng, ss, 15, 160)
            if not t:
                continue
            made += 1
            out.append(
                {
                    "id": rid("crop-", t[:300]),
                    "group": r["group"],
                    "lang": args.lang,
                    "label": label,
                    "domain": r.get("domain"),
                    "source": "crops/" + str(r.get("source", "")).split("/")[0],
                    "model": r.get("model", ""),
                    "text": t,
                }
            )
    rng.shuffle(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    mixed = [r for r in out if r["label"] == "mixed"]
    frac = sum(r["ai_words"] for r in mixed) / max(1, sum(len(r["text"].split()) for r in mixed))
    print(f"{args.lang}: {len(pairs)} pairs -> {n_mixed} passage documents ({frac:.0%} generated words), "
          f"{len(out) - n_mixed} crops")


if __name__ == "__main__":
    main()
