# /// script
# requires-python = ">=3.11"
# ///
"""Acceptance test for `clear`: does the span feedback improve a draft?

Two arms over the same draft, rewritten by the same model in one pass:

    control    "improve this paragraph", no tool output
    guided     the draft plus the flagged spans and their named reasons, with an
               instruction to rewrite only those spans

The only difference between the arms is whether bloat-clearing's feedback was in
the prompt, so a blind preference between them measures the feedback, not the
second pass. Writes pairs.jsonl in the blind-page shape plus a hidden key.

    uv run eval/preference/rewrite_arms.py --model-dir ... --calibration ... --limit 60
"""

import argparse
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
BIN = HERE.parent.parent / "target" / "release" / "bloat-clearing"

CONTROL = "Improve this paragraph. Return only the paragraph.\n\n{text}"
GUIDED = (
    "Improve this paragraph. A prose checker flagged the spans listed below as reading generic or formulaic. "
    "Rewrite those spans and leave the rest of the paragraph as it is. Return only the paragraph.\n\n"
    "Paragraph:\n{text}\n\nFlagged spans:\n{spans}"
)


def cli(model: str, prompt: str) -> str:
    p = subprocess.run(["claude", "-p", "--model", model, prompt], capture_output=True, text=True, timeout=300)
    return " ".join(p.stdout.split()) if p.returncode == 0 else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    ap.add_argument("--calibration")
    ap.add_argument("--model", default="sonnet", help="CLI model that does both rewrites")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--min-spans", type=int, default=2, help="skip drafts with fewer flagged spans")
    ap.add_argument("--out", default=str(HERE / "pairs_rewrite.jsonl"))
    args = ap.parse_args()

    extra = []
    if args.model_dir:
        extra += ["--model-dir", args.model_dir]
    if args.calibration:
        extra += ["--calibration", args.calibration]
    prompts = {json.loads(l)["n"]: json.loads(l)["prompt"] for l in (HERE / "prompts.jsonl").read_text().splitlines()}
    drafts = [json.loads(l) for l in (HERE / "cand_1.jsonl").read_text().splitlines()][: args.limit]
    rng = random.Random(4242)

    def score(text: str) -> dict:
        out = subprocess.run([str(BIN), "score", "--lang", "en", "--format", "plain", *extra],
                             input=text, capture_output=True, text=True, check=True)
        return json.loads(out.stdout)

    def one(d: dict):
        r = score(d["text"])
        spans = [s for s in r["spans"] if s["level"] != "clean"]
        if len(spans) < args.min_spans:
            return None
        listed = "\n".join(f'- "{s["text"]}" ({", ".join(h["reason"] for h in s["hits"]) or "reads generic"})' for s in spans[:6])
        control = cli(args.model, CONTROL.format(text=d["text"]))
        guided = cli(args.model, GUIDED.format(text=d["text"], spans=listed))
        if not control or not guided:
            return None
        left, right = ("control", control), ("guided", guided)
        if rng.random() < 0.5:
            left, right = right, left
        return {
            "n": d["n"],
            "prompt": prompts[d["n"]],
            "draft": d["text"],
            "left": left[1],
            "right": right[1],
            "key": {"left": left[0], "right": right[0]},
            "scores": {
                "draft": r["doc"]["score"],
                "control": score(control)["doc"]["score"],
                "guided": score(guided)["doc"]["score"],
                "flagged_spans": len(spans),
            },
        }

    with ThreadPoolExecutor(4) as ex:
        rows = [r for r in ex.map(one, drafts) if r]
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    d = sum(r["scores"]["draft"] for r in rows) / max(1, len(rows))
    c = sum(r["scores"]["control"] for r in rows) / max(1, len(rows))
    g = sum(r["scores"]["guided"] for r in rows) / max(1, len(rows))
    print(f"{len(rows)} pairs; mean score draft {d:.3f}, control rewrite {c:.3f}, guided rewrite {g:.3f}")


if __name__ == "__main__":
    main()
