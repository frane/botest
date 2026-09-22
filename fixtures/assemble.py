# /// script
# requires-python = ">=3.11"
# ///
"""Turns the raw generation outputs into fixture files.

llm/out_<model>.jsonl  ->  llm/en.jsonl, llm/de.jsonl
polished/out.jsonl, polished/out_rewrite.jsonl  ->  polished/pairs.jsonl (edit ratios filled in by the eval binary)

The raw outputs were produced on 2026-09-22 by Claude Code subagents, one per model,
each given the prompts in llm/prompts_<model>.jsonl and asked to answer each prompt
the way it would answer a user in chat. See README.md in this directory.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
MODELS = {
    "haiku": "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-5",
    "opus": "claude-opus-5",
}
DATE = "2026-09-22"
POLISH_MODEL = "claude-sonnet-5"


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main() -> None:
    out = {"en": [], "de": []}
    for short, full in MODELS.items():
        for r in rows(HERE / "llm" / f"out_{short}.jsonl"):
            out[r["lang"]].append(
                {
                    "id": f"g-{r['lang']}-{r['n']:03d}",
                    "lang": r["lang"],
                    "label": "llm",
                    "domain": r["domain"],
                    "model": full,
                    "generated": DATE,
                    "prompt": r["prompt"],
                    "text": " ".join(r["text"].split()),
                }
            )
    for lang, items in out.items():
        items.sort(key=lambda r: r["id"])
        (HERE / "llm" / f"{lang}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))
        print(lang, len(items))

    human = {r["id"]: r for lang in ("en", "de") for r in rows(HERE / "human" / f"{lang}.jsonl")}
    pairs = []
    for pass_name, file in (("polish", "out.jsonl"), ("rewrite", "out_rewrite.jsonl")):
        path = HERE / "polished" / file
        if not path.exists():
            continue
        for r in rows(path):
            pairs.append(
                {
                    "id": r["id"],
                    "lang": r["lang"],
                    "pass": pass_name,
                    "human": human[r["id"]]["text"],
                    "polished": " ".join(r["polished"].split()),
                    "polish_model": POLISH_MODEL,
                }
            )
    (HERE / "polished" / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    print("pairs", len(pairs))


if __name__ == "__main__":
    main()
