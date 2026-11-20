# /// script
# requires-python = ">=3.11"
# dependencies = ["datasets>=3.0"]
# ///
"""Questions with a real, dated, human answer: the input to `gen.py --mode chat`.

Why this exists. Every generated example this project had came from one of two
instructions: "write a text on the same subject as the passage below, in the same
genre", or "rewrite this passage". Both hand the model a finished human document and
ask it to imitate that document's register, so the positive class is a model pretending
to be an arXiv abstract or a Wikipedia lead. A model answering a person's question in
its own voice never appeared once - and that is what people paste into a detector.

The pairing matters more than the generation. Each row here carries a question and the
human answer that question actually received before 2022. The generated answer becomes a
positive and the human answer the negative, so the two classes differ by who wrote them
and not by topic, task, length or register. Without that, a detector can score well by
learning "technical answer to a question" and be worthless.

Sites: only those outside HELDOUT_SE_SITES, which is what `stackexchange_train` uses, so
nothing here touches the five sites the frozen held-out set and the self-correction study
are drawn from. Ids already in the frozen held-out set are dropped as well.

    uv run training/build_chat_tasks.py --limit 5000 --out runs/v1/chat/tasks.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from botest_training.sources import HELDOUT_SE_SITES, _clean, _parquet, _se_site  # noqa: E402

HERE = Path(__file__).resolve().parent
WORDS = re.compile(r"\w+")
# Every frozen set whose documents must not become training prompts.
FROZEN = [
    HERE / "runs/v1/heldout/test.jsonl",
    HERE.parent / "eval/selfcorrection/tasks_d1.jsonl",
    HERE.parent / "eval/selfcorrection/tasks_d2.jsonl",
]


def frozen_ids() -> set[str]:
    out: set[str] = set()
    for p in FROZEN:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            rid = str(json.loads(line).get("id", ""))
            # ids are prefixed differently per set; keep the numeric tail, which is the
            # Stack Exchange post id in all of them.
            out.add(rid.split("-")[-1])
    return out


def n_words(t: str) -> int:
    return len(WORDS.findall(t))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=91)
    ap.add_argument("--out", type=Path, default=HERE / "runs/v1/chat/tasks.jsonl")
    ap.add_argument("--scan", type=int, default=200_000, help="rows to stream before giving up")
    args = ap.parse_args()

    seen = frozen_ids()
    print(f"excluding {len(seen)} ids that belong to a frozen set", file=sys.stderr)
    ds = _parquet("common-pile/stackexchange", "default", "train", args.seed, args.scan)
    out, kept_sites = [], {}
    for r in ds:
        created = str(r.get("created", ""))
        if not created.startswith(("2008", "2009", "201", "2020", "2021")):
            continue
        site = _se_site(r)
        # The held-out sites stay held out, including for prompts.
        if not site or site in HELDOUT_SE_SITES or str(r["id"]) in seen:
            continue
        blocks = [b.strip() for b in (r["text"] or "").split("\n\n") if b.strip()]
        if len(blocks) < 2:
            continue
        question, answer = _clean(blocks[0]), _clean(blocks[1])
        # Code fences would make the task about reproducing code rather than prose, and
        # the detector's claim is about prose.
        if "```" in question or "```" in answer:
            continue
        if not (30 <= n_words(question) <= 250 and 80 <= n_words(answer) <= 320):
            continue
        out.append(
            {
                "id": f"chat-{r['id']}",
                "group": f"chat-{r['id']}",
                "lang": "en",
                "domain": "forum",
                "site": site,
                "dated": created[:10],
                "question": question,
                "reference": answer,
                "reference_words": n_words(answer),
            }
        )
        kept_sites[site] = kept_sites.get(site, 0) + 1
        if len(out) >= args.limit:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"wrote {len(out)} question/answer pairs to {args.out}", file=sys.stderr)
    for site, n in sorted(kept_sites.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {site}: {n}", file=sys.stderr)

    # The human side, ready to join the training corpus as the negative for each prompt.
    # Named after the task file rather than fixed: two task sets in one directory both
    # wrote "human.jsonl" and the second silently replaced the first.
    human = args.out.with_name(args.out.stem + "_human.jsonl")
    human.write_text(
        "".join(
            json.dumps(
                {
                    "id": r["id"] + "-human",
                    "group": r["group"],
                    "lang": "en",
                    "label": "human",
                    "domain": "forum",
                    "source": f"stackexchange_train/{r['site']}",
                    "model": "",
                    "dated": r["dated"],
                    "text": r["reference"],
                },
                ensure_ascii=False,
            )
            + "\n"
            for r in out
        )
    )
    print(f"wrote {len(out)} human answers to {human}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
