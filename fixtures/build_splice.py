# /// script
# requires-python = ">=3.11"
# ///
"""Build the splice fixtures: documents whose provenance changes inside the text.

Two directions, because a span score has to move both ways:
  ai_in_human    generated sentences inserted into a human paragraph
  human_in_ai    human sentences inserted into a generated paragraph

Positions (start, middle, end) and lengths (1, 2, 3 sentences) are varied, and
`ai_spans` gives the character ranges of the generated part in the merged text, so
a sentence counts as generated when most of it lies inside those ranges.

Deterministic: same inputs, same output.   uv run fixtures/build_splice.py
"""

import json
import random
import re
from pathlib import Path

HERE = Path(__file__).parent
SENT = re.compile(r"(?<=[.!?])\s+")
#: Chinese and Japanese end a sentence with an ideographic full stop and put no space
#: after it, so the Latin rule split those texts into one sentence and the splice builder
#: reported "not enough documents" for Japanese and 32 for Chinese.
SENT_CJK = re.compile(r"(?<=[。！？])")


def sents(t: str) -> list[str]:
    t = t.strip()
    parts = SENT_CJK.split(t) if any(c in t for c in "。！？") else SENT.split(t)
    return [s.strip() for s in parts if s.strip()]


def merge(host: list[str], guest: list[str], at: int, sep: str = " ") -> tuple[str, list[list[int]]]:
    """Splice `guest` into `host` at sentence `at`, and give the character ranges it took.

    `sep` is empty for languages that do not put a space between sentences: joining
    Japanese with spaces would leave a mark on every spliced document that no real text
    has, and the detector would be scored on an artefact of this script."""
    merged = host[:at] + guest + host[at:]
    text = sep.join(merged)
    start = len(sep.join(host[:at])) + len(sep) if at else 0
    spans, pos = [], start
    for s in guest:
        spans.append([pos, pos + len(s)])
        pos += len(s) + len(sep)
    assert text[spans[0][0] : spans[0][1]] == guest[0]
    return text, spans


#: Each language's frozen held-out set, which is where spliced documents for a language
#: other than English or German have to come from: the repository fixtures only ever had
#: `human/en.jsonl` and `human/de.jsonl`, so the localisation gate - the inserted run
#: standing out in at least 80% of documents - had no data for any other language, while
#: those languages were being called supported. Both sides are already held out, so a
#: document spliced from them is held out by construction.
HELDOUT = Path(__file__).resolve().parents[1] / "training" / "runs" / "v1"


def from_heldout(lang: str) -> tuple[list[dict], list[dict]]:
    p = HELDOUT / ("heldout/test.jsonl" if lang == "en" else f"lang/{lang}/heldout/test.jsonl")
    if not p.exists():
        return [], []
    human, llm = [], []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        # Long enough to splice into, short enough that one document is one register.
        if len(sents(r.get("text", ""))) < 4:
            continue
        (human if r["label"] == "human" else llm if r["label"] == "ai" else []).append(r)
    return human[:400], llm[:400]


def main() -> None:
    import sys

    out_dir = HERE / "splice"
    out_dir.mkdir(exist_ok=True)
    langs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["en", "de"]
    for lang in langs:
        fx_h, fx_l = HERE / "human" / f"{lang}.jsonl", HERE / "llm" / f"{lang}.jsonl"
        if fx_h.exists() and fx_l.exists():
            human = [json.loads(l) for l in fx_h.read_text().splitlines()]
            llm = [json.loads(l) for l in fx_l.read_text().splitlines()]
        else:
            human, llm = from_heldout(lang)
        if len(human) < 4 or len(llm) < 4:
            print(f"{lang}: not enough documents to splice", file=sys.stderr)
            continue
        rng = random.Random(99)
        rows = []
        for direction, hosts, guests in (("ai_in_human", human, llm), ("human_in_ai", llm, human)):
            for i, host_doc in enumerate(hosts):
                hs = sents(host_doc["text"])
                if len(hs) < 4:
                    continue
                guest_doc = guests[(i * 7 + 3) % len(guests)]
                gs = sents(guest_doc["text"])
                if len(gs) < 3:
                    continue
                take = 1 + (i % 3)
                where = ("start", "middle", "end")[i % 3]
                at = {"start": 1, "middle": len(hs) // 2, "end": len(hs) - 1}[where]
                guest = gs[1 : 1 + take]
                sep = "" if any(c in host_doc["text"] for c in "。！？") else " "
                text, guest_spans = merge(hs, guest, at, sep)
                # ai_spans always marks the generated part, whichever side was inserted.
                if direction == "ai_in_human":
                    ai_spans = guest_spans
                else:
                    host_start = len(sep.join(hs[:at])) + len(sep) if at else 0
                    guest_len = len(sep.join(guest))
                    ai_spans = [[0, max(host_start - len(sep), 0)]] if at else []
                    ai_spans.append([host_start + guest_len + len(sep), len(text)])
                    ai_spans = [s for s in ai_spans if s[1] > s[0]]
                rows.append(
                    {
                        "id": f"splice-{lang}-{direction}-{i:03d}",
                        "lang": lang,
                        "label": "mixed",
                        "domain": host_doc.get("domain", "unknown"),
                        "direction": direction,
                        "position": where,
                        "inserted_sentences": take,
                        "text": text,
                        "ai_spans": ai_spans,
                        "inserted_spans": guest_spans,
                    }
                )
        rng.shuffle(rows)
        (out_dir / f"{lang}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{lang}: {len(rows)} spliced documents")


if __name__ == "__main__":
    main()
