# /// script
# requires-python = ">=3.11"
# dependencies = ["datasets>=3.0"]
# ///
"""T3 task sets: prompts that have a real pre-2022 human answer.

D1  Stack Exchange question -> the human answer that was accepted on the site.
    Drawn only from the five sites excluded from training by HELDOUT_SE_SITES, and
    every held-out document id is excluded, so neither the model nor the frozen
    held-out set has seen these texts.
D2  arXiv title -> the human abstract, from the 2021 dump, excluding held-out ids.

150 tasks per domain: the first 30 are dev (used to fit the style detector and to
tune nothing else), the remaining 120 are test.

    uv run eval/selfcorrection/build_tasks.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training" / "src"))

from bloat_clearing_training.sources import HELDOUT_SE_SITES, _clean, _parquet, _se_site  # noqa: E402

HERE = Path(__file__).parent
HELDOUT = Path(__file__).resolve().parents[2] / "training" / "runs" / "v1" / "heldout" / "test.jsonl"
WORDS = re.compile(r"\w+")


def held_out_ids() -> set[str]:
    if not HELDOUT.exists():
        return set()
    out = set()
    for line in HELDOUT.read_text().splitlines():
        r = json.loads(line)
        out.add(r["id"].split("-", 1)[-1])
    return out


def n_words(t: str) -> int:
    return len(WORDS.findall(t))


def d1(limit: int, seen: set[str]) -> list[dict]:
    """Stack Exchange question and its human answer, pre-2022, sites kept out of training."""
    ds = _parquet("common-pile/stackexchange", "default", "train", 77, 10_000)
    out = []
    for r in ds:
        created = str(r.get("created", ""))
        if not created.startswith(("2008", "2009", "201", "2020", "2021")):
            continue
        if _se_site(r) not in HELDOUT_SE_SITES or str(r["id"]) in seen:
            continue
        blocks = [b.strip() for b in (r["text"] or "").split("\n\n") if b.strip()]
        if len(blocks) < 2:
            continue
        question, answer = _clean(blocks[0]), _clean(blocks[1])
        if not (30 <= n_words(question) <= 250 and 80 <= n_words(answer) <= 320):
            continue
        out.append(
            {
                "id": f"d1-{r['id']}",
                "domain": "stackexchange_qa",
                "site": _se_site(r),
                "dated": created[:10],
                "prompt": f"Answer this question as a knowledgeable person would on a technical Q&A site. "
                f"Aim for about {n_words(answer)} words.\n\n{question}",
                "reference": answer,
                "reference_words": n_words(answer),
            }
        )
        if len(out) >= limit:
            return out
    return out


def d2(limit: int, seen: set[str]) -> list[dict]:
    """arXiv title -> human abstract, 2021 dump, held-out ids excluded."""
    ds = _parquet("gfissore/arxiv-abstracts-2021", "default", "train", 78, 10_000)
    out = []
    for r in ds:
        if str(r["id"]) in seen:
            continue
        abstract = _clean(r["abstract"] or "")
        title = _clean(r["title"] or "")
        if not (80 <= n_words(abstract) <= 300 and n_words(title) >= 4):
            continue
        cats = (r.get("categories") or [""])[0] if isinstance(r.get("categories"), list) else str(r.get("categories") or "")
        out.append(
            {
                "id": f"d2-{r['id']}",
                "domain": "arxiv_abstract",
                "site": cats,
                "dated": "<=2021",
                "prompt": f"Write the abstract for a paper titled \"{title}\" in the area {cats}. "
                f"Aim for about {n_words(abstract)} words.",
                "reference": abstract,
                "reference_words": n_words(abstract),
            }
        )
        if len(out) >= limit:
            return out
    return out


def main() -> None:
    seen = held_out_ids()
    for name, fn in (("d1", d1), ("d2", d2)):
        rows = fn(150, seen)
        for i, r in enumerate(rows):
            r["split"] = "dev" if i < 30 else "test"
        (HERE / f"tasks_{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        dev = sum(1 for r in rows if r["split"] == "dev")
        print(f"{name}: {len(rows)} tasks ({dev} dev, {len(rows) - dev} test), held-out ids excluded: {len(seen)}")


if __name__ == "__main__":
    main()
