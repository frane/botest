#!/usr/bin/env python3
"""Spliced training documents whose inserted sentences are about the SAME THING.

`mixed.py` builds the only sentence-level supervision this model has ever had at scale,
and it builds it from the wrong pool:

    pool = by_domain.get(h["domain"]) or gen
    gs = sentences(rng.choice(pool)["text"])

"Domain" is `wikipedia` or `literary`, not a subject, so a German training document ends
up with the distance from Leipzig to Naples spliced into a biography of Leibniz. A head
trained on that learns that a generated sentence is one that is *about something else*.
Measured consequence: localisation AUROC 0.95+ on the matching easy fixture and 0.629 on
`fixtures/splice_ontopic`, where the subject never changes. German training holds 7,625 of
these against 1,185 on-topic `polished` documents - the wrong lesson outnumbers the right
one more than six to one.

This builds the same record shape from the aligned pairs instead. For a `polished` row
there is a `human` row with the same `group`: the model was handed that exact document and
rewrote it. Substituting a run of polished sentences back into the human original gives a
document where provenance changes mid-paragraph and nothing else does - same subject, same
facts, same order. The only available signal is the writing, which is the signal we want
the head to learn.

Same output shape as `mixed.py` (label `mixed`, character `ai_spans`, `ai_words`,
`direction`), so `labels.py` consumes it unchanged and no trainer change is needed.

    uv run python -m botest_training.mixed_ontopic \
        --data training/runs/v1/lang/de/data/train.jsonl --lang de \
        --out training/runs/v1/lang/de/mixed/ontopic.jsonl

Never run this against a held-out or validation split: `fixtures/splice_ontopic` is built
from held-out pairs and is the set that measures whether this worked. Training on the
same pairs would make that measurement meaningless. The script refuses a path containing
`heldout` or `test` for that reason.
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


def words(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


def similarity(a: str, b: str) -> float:
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def align(hs: list[str], ps: list[str], floor: float = 0.3) -> list[tuple[int, int]]:
    """Which human sentence each polished sentence was rewritten from.

    Requiring equal sentence counts threw away 507 of 1,179 German pairs - 192 of them off
    by a single sentence - because a rewrite is free to split or merge. This is an ordinary
    global alignment over sentence similarity, which recovers those: a pair is returned only
    where both sides matched each other above `floor`, so a split sentence simply yields one
    match and the rest are left unaligned rather than mislabelled. Documents are tens of
    sentences long, so the quadratic table costs nothing.
    """
    n, m = len(hs), len(ps)
    gap = -0.25
    sim = [[similarity(a, b) for b in ps] for a in hs]
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    # The direction taken into each cell. Recovering it by comparing accumulated floats
    # for equality does not work - the sums are reached by different addition orders and
    # compare unequal - which sent the traceback down gap branches and lost alignments
    # the table had actually found.
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0], back[i][0] = d[i - 1][0] + gap, 1
    for j in range(1, m + 1):
        d[0][j], back[0][j] = d[0][j - 1] + gap, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag, up, left = d[i - 1][j - 1] + sim[i - 1][j - 1], d[i - 1][j] + gap, d[i][j - 1] + gap
            best = max(diag, up, left)
            d[i][j] = best
            back[i][j] = 0 if best == diag else (1 if best == up else 2)
    out: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        move = back[i][j]
        if move == 0:
            if sim[i - 1][j - 1] >= floor:
                out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    out.reverse()
    return out


def build(human_text: str, polished_text: str, rng: random.Random, max_run: int) -> dict | None:
    """One document: the human text with a run of its polished rewrite substituted in.

    Substituted, not inserted. The polished sentence replaces the human sentence it was
    rewritten from, so the document keeps its length and its facts and differs only in who
    wrote those sentences. An insertion would leave the human original beside its own
    rewrite, which is a different and much easier task.
    """
    hs, ps = sentences(human_text), sentences(polished_text)
    if len(hs) < 4 or len(ps) < 4:
        return None
    pairs = align(hs, ps)
    # A run of consecutive aligned sentences, so the substituted block is contiguous in
    # both documents and the rest of the text is untouched human writing.
    runs: list[list[tuple[int, int]]] = []
    for p in pairs:
        if runs and p[0] == runs[-1][-1][0] + 1 and p[1] == runs[-1][-1][1] + 1:
            runs[-1].append(p)
        else:
            runs.append([p])
    # Every candidate block: a sub-run of `max_run` sentences or fewer that neither opens
    # nor closes the document. The constraint belongs here and not on the whole run - when
    # a rewrite aligns cleanly there is exactly one run covering every sentence, so
    # filtering runs by where they start discarded every usable pair.
    candidates: list[list[tuple[int, int]]] = []
    for run in runs:
        for take in range(1, min(max_run, len(run)) + 1):
            for off in range(0, len(run) - take + 1):
                block = run[off : off + take]
                if block[0][0] >= 1 and block[-1][0] + 1 <= len(hs) - 1:
                    candidates.append(block)
    if not candidates:
        return None
    chosen = rng.choice(candidates)
    take = len(chosen)
    at = chosen[0][0]
    merged = hs[:at] + [ps[j] for _, j in chosen] + hs[at + take :]
    # A rewrite that changed nothing carries no signal and would train the head that an
    # untouched sentence is generated.
    if merged[at : at + take] == hs[at : at + take]:
        return None
    text = " ".join(merged)
    prefix = len(" ".join(hs[:at])) + 1 if at else 0
    spans, pos = [], prefix
    for s in merged[at : at + take]:
        spans.append([pos, pos + len(s)])
        pos += len(s) + 1
    if text[spans[0][0] : spans[0][1]] != merged[at]:
        return None
    return {
        "text": text,
        "ai_spans": spans,
        "ai_words": sum(len(text[a:b].split()) for a, b in spans),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="a TRAIN split holding human and polished rows")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--max-run", type=int, default=3, help="longest run of rewritten sentences")
    ap.add_argument("--per-pair", type=int, default=2, help="documents to build from each aligned pair")
    args = ap.parse_args()

    low = str(args.data).lower()
    if "heldout" in low or "test" in low or "val" in low:
        print(f"refusing {args.data}: this builds TRAINING data, and the on-topic fixture that "
              f"measures it is built from held-out pairs. Training on them would make the "
              f"measurement meaningless.")
        return 2

    rng = random.Random(args.seed)
    # Two shapes in this repository. A per-language split pairs a `polished` row with the
    # `human` row sharing its `group`; the generation output in runs/v1/gen carries the
    # original inline as `human_text`, which is how English is stored. Both give the same
    # thing - a document and the model's rewrite of it - so both are accepted.
    by_group: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    inline: list[tuple[str, dict, dict]] = []
    for line in args.data.open():
        d = json.loads(line)
        if d.get("label") == "polished" and d.get("human_text"):
            inline.append((d.get("group") or d["id"], {"text": d["human_text"], **{k: d[k] for k in ("domain", "source") if k in d}}, d))
        elif d.get("label") in ("human", "polished") and d.get("group"):
            by_group[d["group"]][d["label"]] = d

    pairs = [(g, v["human"], v["polished"]) for g, v in by_group.items() if "human" in v and "polished" in v]
    pairs += inline
    pairs.sort(key=lambda p: p[0])
    rng.shuffle(pairs)

    out, aligned, written = [], 0, 0
    for group, h, p in pairs:
        made = 0
        for _ in range(args.per_pair * 3):  # attempts; alignment and no-op rewrites drop some
            if made >= args.per_pair:
                break
            rec = build(h["text"], p["text"], rng, args.max_run)
            if rec is None:
                continue
            made += 1
            out.append(
                {
                    "id": "mixot-" + hashlib.sha1(rec["text"][:200].encode()).hexdigest()[:16],
                    "group": group,
                    "lang": args.lang,
                    "label": "mixed",
                    "domain": h.get("domain", ""),
                    "source": "mixed_ontopic/" + str(h.get("source", "")).split("/")[0],
                    "model": p.get("model", ""),
                    "text": rec["text"],
                    "ai_spans": rec["ai_spans"],
                    "ai_words": rec["ai_words"],
                    "direction": "ai_in_human",
                }
            )
        aligned += made > 0
        written += made

    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with args.out.open("w") as f:
        for r in out:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    frac = sum(r["ai_words"] for r in out) / max(sum(len(r["text"].split()) for r in out), 1)
    print(f"{len(seen)} on-topic mixed documents from {aligned} of {len(pairs)} aligned pairs "
          f"({frac:.1%} of words rewritten) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
