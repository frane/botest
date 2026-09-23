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


def sents(t: str) -> list[str]:
    return [s for s in SENT.split(t.strip()) if s.strip()]


def merge(host: list[str], guest: list[str], at: int) -> tuple[str, list[list[int]]]:
    merged = host[:at] + guest + host[at:]
    text = " ".join(merged)
    start = len(" ".join(host[:at])) + 1 if at else 0
    spans, pos = [], start
    for s in guest:
        spans.append([pos, pos + len(s)])
        pos += len(s) + 1
    assert text[spans[0][0] : spans[0][1]] == guest[0]
    return text, spans


def main() -> None:
    out_dir = HERE / "splice"
    out_dir.mkdir(exist_ok=True)
    for lang in ("en", "de"):
        human = [json.loads(l) for l in (HERE / "human" / f"{lang}.jsonl").read_text().splitlines()]
        llm = [json.loads(l) for l in (HERE / "llm" / f"{lang}.jsonl").read_text().splitlines()]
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
                text, guest_spans = merge(hs, guest, at)
                # ai_spans always marks the generated part, whichever side was inserted.
                if direction == "ai_in_human":
                    ai_spans = guest_spans
                else:
                    host_start = len(" ".join(hs[:at])) + 1 if at else 0
                    guest_len = len(" ".join(guest))
                    ai_spans = [[0, host_start - 1]] if at else []
                    ai_spans.append([host_start + guest_len + 1, len(text)])
                    ai_spans = [s for s in ai_spans if s[1] > s[0]]
                rows.append(
                    {
                        "id": f"splice-{lang}-{direction}-{i:03d}",
                        "lang": lang,
                        "label": "mixed",
                        "domain": host_doc["domain"],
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
