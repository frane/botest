# /// script
# requires-python = ">=3.11"
# ///
"""Freeze the assistant-register held-out set: a model answering a question, against the
human answer the same question actually received before 2022.

This register had no evaluation at all. The headline numbers of this project are measured
on a set where 0.0% of the generated documents contain a bulleted or labelled list and
0.1% contain an emoji, because every generated example came from "imitate this document"
or "rewrite this document". A model answering a person is a different distribution, and
it is the one people paste into a detector.

Two sources, both already paid for or already built:

  selfcorrection  the A0 arm of eval/selfcorrection: 480 model answers to Stack Exchange
                  and arXiv prompts drawn from the five HELDOUT_SE_SITES, with the 240
                  human answers to those same questions. Frozen when that study was run.
  chat            runs/v1/chat/heldout_*: questions disjoint from the chat training
                  questions, the held-out prompt wording, and the held-out generator
                  families, built the same way every other held-out set here is.

    uv run training/build_chat_heldout.py

Writes runs/v1/chat/heldout/test.jsonl in the shape botest-eval reads, so it gates like
any other slice. Refuses to overwrite: a frozen set is frozen.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SC = ROOT / "eval" / "selfcorrection"
MIN_WORDS = 40


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "runs/v1/chat/heldout/test.jsonl")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        print(f"{args.out} exists and is frozen; --force to rewrite", file=sys.stderr)
        return 1

    out: list[dict] = []

    def add(r: dict, label: str, domain: str, source: str, model: str = "") -> None:
        text = (r.get("text") or "").strip()
        if len(text.split()) < MIN_WORDS:
            return
        out.append(
            {
                "id": f"{source}-{r['id']}-{label}",
                "group": str(r["id"]),
                "lang": "en",
                "label": label,
                "domain": domain,
                "source": source,
                "model": model or r.get("generator", ""),
                "text": text,
            }
        )

    # The self-correction A0 arm: the model's own first answer, no rewriting of any kind.
    # Later arms in that study rewrite against a detector's score, which is exactly what
    # this project refuses to train on, so only A0 is taken.
    for d, domain in (("d1", "qa_technical"), ("d2", "qa_scientific")):
        for r in rows(SC / f"human_{d}.jsonl"):
            add(r, "human", domain, "selfcorrection")
        for arm in ("open", "frontier"):
            for r in rows(SC / f"out_{d}_A0_{arm}.jsonl"):
                add(r, "ai", domain, "selfcorrection")

    for r in rows(HERE / "runs/v1/chat/heldout_tasks_human.jsonl"):
        add(r, "human", "qa_technical", "chat_heldout")
    for r in rows(HERE / "runs/v1/chat/heldout_ai.jsonl"):
        add(r, "ai", "qa_technical", "chat_heldout")

    if not out:
        print("nothing to write: generate runs/v1/chat/heldout_ai.jsonl first", file=sys.stderr)
        return 1

    # A document may not sit on both sides, and a question's human answer and generated
    # answer share a group so a split never separates them.
    by_group = collections.Counter(r["group"] for r in out)
    counts = collections.Counter((r["source"], r["domain"], r["label"]) for r in out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))

    print(f"wrote {len(out)} documents to {args.out}", file=sys.stderr)
    print(f"{len(by_group)} distinct questions", file=sys.stderr)
    print("\n| source | domain | label | documents |")
    print("|---|---|---|---|")
    for (source, domain, label), n in sorted(counts.items()):
        print(f"| {source} | {domain} | {label} | {n} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
