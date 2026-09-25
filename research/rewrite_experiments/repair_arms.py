# /// script
# requires-python = ">=3.11"
# ///
"""Objective test of the `clear` claim: does our feedback send edits to the right place?

Base texts are the splice fixtures: a human paragraph with known generated sentences
inserted. Ground truth is therefore known, and no human has to judge which of two
machine rewrites reads better.

Two arms, same model, one pass each:
    control   "edit this passage so it reads in one consistent voice"
    guided    the same instruction plus our flagged spans and their reasons

Each output is diffed against the input at word level. Then, against the known
spliced span:
    recall     share of spliced words the arm changed          (did it fix the defect)
    precision  share of changed words that were spliced        (did it leave the rest alone)

    uv run eval/preference/repair_arms.py --model-dir ... --calibration ... --limit 40
"""

import argparse
import difflib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent.parent
BIN = REPO / "target" / "release" / "bloat-clearing"
WORD = re.compile(r"\w+", re.UNICODE)

CONTROL = "Edit this passage so it reads in one consistent voice. Change only what needs changing. Return only the passage.\n\n{text}"
GUIDED = (
    "Edit this passage so it reads in one consistent voice. A prose checker flagged the spans below as reading "
    "generic or machine-written. Change those and leave the rest of the passage alone. Return only the passage.\n\n"
    "Passage:\n{text}\n\nFlagged spans:\n{spans}"
)


def words_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group().lower(), m.start(), m.end()) for m in WORD.finditer(text)]


def changed_word_indexes(before: str, after: str) -> set[int]:
    """Indexes of `before` words that the rewrite did not keep."""
    wb = [w for w, _, _ in words_with_spans(before)]
    wa = [w for w, _, _ in words_with_spans(after)]
    kept = set()
    for block in difflib.SequenceMatcher(a=wb, b=wa, autojunk=False).get_matching_blocks():
        kept.update(range(block.a, block.a + block.size))
    return set(range(len(wb))) - kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    ap.add_argument("--calibration")
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", default=str(HERE / "repair_arms.jsonl"))
    args = ap.parse_args()

    extra = []
    if args.model_dir:
        extra += ["--model-dir", args.model_dir]
    if args.calibration:
        extra += ["--calibration", args.calibration]

    rows = [json.loads(l) for l in (REPO / "fixtures" / "splice" / f"{args.lang}.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["direction"] == "ai_in_human"][: args.limit]

    def cli(prompt: str) -> str:
        p = subprocess.run(["claude", "-p", "--model", args.model, prompt], capture_output=True, text=True, timeout=300)
        return " ".join(p.stdout.split()) if p.returncode == 0 else ""

    def one(r: dict):
        scored = json.loads(
            subprocess.run([str(BIN), "score", "--lang", args.lang, "--format", "plain", *extra],
                           input=r["text"], capture_output=True, text=True, check=True).stdout
        )
        spans = [s for s in scored["spans"] if s["level"] != "clean"]
        if not spans:
            return None
        listed = "\n".join(f'- "{s["text"]}" ({", ".join(h["reason"] for h in s["hits"]) or "reads generic"})' for s in spans[:6])
        outs = {"control": cli(CONTROL.format(text=r["text"])), "guided": CONTROL and cli(GUIDED.format(text=r["text"], spans=listed))}
        if not all(outs.values()):
            return None
        # Ground truth: word indexes inside the spliced (generated) spans.
        ws = words_with_spans(r["text"])
        truth = {i for i, (_, a, b) in enumerate(ws) if any(x < b and a < y for x, y in r["inserted_spans"])}
        res = {"id": r["id"], "position": r["position"], "inserted_sentences": r["inserted_sentences"], "truth": len(truth), "arms": {}}
        for arm, text in outs.items():
            ch = changed_word_indexes(r["text"], text)
            hit = len(ch & truth)
            res["arms"][arm] = {
                "changed": len(ch),
                "recall": round(hit / max(1, len(truth)), 3),
                "precision": round(hit / max(1, len(ch)), 3),
            }
        return res

    with ThreadPoolExecutor(4) as ex:
        out = [r for r in ex.map(one, rows) if r]
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} documents")
    for arm in ("control", "guided"):
        rec = sum(r["arms"][arm]["recall"] for r in out) / max(1, len(out))
        pre = sum(r["arms"][arm]["precision"] for r in out) / max(1, len(out))
        ch = sum(r["arms"][arm]["changed"] for r in out) / max(1, len(out))
        f1 = 2 * rec * pre / max(1e-9, rec + pre)
        print(f"{arm:8} recall {rec:.3f}  precision {pre:.3f}  F1 {f1:.3f}  words changed per document {ch:.1f}")


if __name__ == "__main__":
    main()
