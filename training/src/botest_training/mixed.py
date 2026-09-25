"""Mixed-provenance documents: human text with generated sentences spliced in.

Training on whole documents labelled uniformly teaches a document-level classifier,
which is what round 2 became: it scores a generated document at 0.99 and a human
paragraph holding one generated sentence at 0.00, flagging nothing. A token head
needs documents whose tokens differ in provenance inside one text.

Each record carries `ai_spans`, character ranges of the inserted text. labels.py
gives those tokens the heavy target and the rest the clean one.

    uv run python -m botest_training.mixed --human runs/v1/data_round2/train.jsonl \
        --generated "runs/v1/gen/open_en.jsonl,runs/v1/gen/frontier_en.jsonl" --lang en \
        --limit 12000 --out runs/v1/mixed/en.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

# Latin sentence ends need the following space to avoid splitting "e.g."; Chinese and
# Japanese full stops are unambiguous and are not followed by one.
SENT = re.compile(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f])")


def sentences(text: str) -> list[str]:
    return [s for s in SENT.split(text.strip()) if s.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", required=True, help="JSONL of records to take human documents from")
    ap.add_argument("--generated", required=True, help="comma-separated JSONL files of generated documents")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--reverse", action="store_true",
                    help="splice human sentences into generated documents instead; round 3 failed this direction "
                         "because the training data only ever went one way")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    human = [
        r
        for r in (json.loads(l) for l in Path(args.human).read_text().splitlines() if l.strip())
        if r["label"] == "human" and r["lang"] == args.lang and len(sentences(r["text"])) >= 4
    ]
    gen: list[dict] = []
    for f in args.generated.split(","):
        p = Path(f)
        if p.exists():
            gen += [r for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip()) if r["lang"] == args.lang]
    if not human or not gen:
        raise SystemExit(f"nothing to mix: {len(human)} human, {len(gen)} generated")
    rng.shuffle(human)
    by_domain: dict[str, list[dict]] = {}
    for g in gen:
        by_domain.setdefault(g["domain"], []).append(g)

    if args.reverse:
        # Hosts become generated documents and the inserted run is the human part.
        human, gen = [g for g in gen if len(sentences(g["text"])) >= 4], human
        by_domain = {}
        for g in gen:
            by_domain.setdefault(g["domain"], []).append(g)
        rng.shuffle(human)

    out = []
    for h in human[: args.limit]:
        hs = sentences(h["text"])
        pool = by_domain.get(h["domain"]) or gen
        gs = sentences(rng.choice(pool)["text"])
        if len(gs) < 2:
            continue
        # One to three generated sentences, inserted as one run or two, never at the very start.
        take = rng.randint(1, min(3, len(gs) - 1))
        start = rng.randrange(0, len(gs) - take + 1)
        insert = gs[start : start + take]
        at = rng.randrange(1, len(hs))
        merged = hs[:at] + insert + hs[at:]
        text = " ".join(merged)
        # Character spans of the inserted sentences in the merged text.
        prefix = len(" ".join(hs[:at])) + 1
        spans = []
        pos = prefix
        for s in insert:
            spans.append([pos, pos + len(s)])
            pos += len(s) + 1
        assert text[spans[0][0] : spans[0][1]] == insert[0], "span does not slice back"
        if args.reverse:
            first, last = spans[0][0], spans[-1][1]
            spans = [s for s in ([0, first - 1], [last + 1, len(text)]) if s[1] > s[0]]
        out.append(
            {
                "id": "mix-" + hashlib.sha1(text[:200].encode()).hexdigest()[:16],
                "group": h["group"],
                "lang": args.lang,
                "label": "mixed",
                "domain": h["domain"],
                "source": ("mixed_rev/" if args.reverse else "mixed/") + h["source"].split("/")[0],
                "model": "",
                "text": text,
                "ai_spans": spans,
                "ai_words": sum(len(text[a:b].split()) for a, b in spans),
                "direction": "human_in_ai" if args.reverse else "ai_in_human",
            }
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    frac = sum(r["ai_words"] for r in out) / max(1, sum(len(r["text"].split()) for r in out))
    print(f"{len(out)} mixed documents, {frac:.1%} of words generated")


if __name__ == "__main__":
    main()
