# /// script
# requires-python = ">=3.11"
# ///
"""Blind pairs of (rerank winner, first sample), for the acceptance test.

For each prompt, five independent samples (cand_1..cand_5, one Claude Code
subagent run each, claude-sonnet-5, 2026-09-22) are reranked by the release
binary. Pass --model-dir and --calibration to rerank with the trained model;
without them the placeholder is used. The first sample stands for what an agent
would ship without reranking. When the winner is the first sample, the prompt
has no pair and counts as unchanged.

Writes pairs.jsonl (blind order, hidden key) and prints a summary.
Usage: uv run eval/preference/build_pairs.py [--model-dir DIR --calibration FILE] [--out FILE]
"""

import argparse
import json
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
BIN = HERE.parent.parent / "target" / "release" / "bloat-clearing"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    ap.add_argument("--calibration")
    ap.add_argument("--out", default=str(HERE / "pairs.jsonl"))
    ap.add_argument("--min-gap", type=float, default=0.0, help="skip pairs whose scores differ by less than this")
    args = ap.parse_args()
    extra = []
    if args.model_dir:
        extra += ["--model-dir", args.model_dir]
    if args.calibration:
        extra += ["--calibration", args.calibration]
    prompts = [json.loads(l) for l in (HERE / "prompts.jsonl").read_text().splitlines()]
    cands = {k: {r["n"]: r["text"] for r in map(json.loads, (HERE / f"cand_{k}.jsonl").read_text().splitlines())} for k in range(1, 6)}
    rng = random.Random(20260922)
    pairs, unchanged = [], 0
    for p in prompts:
        n = p["n"]
        texts = [cands[k][n] for k in range(1, 6)]
        payload = json.dumps({"candidates": [{"id": f"cand_{k}", "text": t} for k, t in zip(range(1, 6), texts)]})
        out = subprocess.run([str(BIN), "rerank", "--json", "--lang", "en", "--format", "plain", *extra], input=payload, capture_output=True, text=True, check=True)
        r = json.loads(out.stdout)
        scores = {x["id"]: x["score"] for x in r["ranking"]}
        winner = r["ranking"][0]["id"]
        if winner == "cand_1" or abs(scores[winner] - scores["cand_1"]) < args.min_gap:
            unchanged += 1
            continue
        a, b = ("rerank", winner), ("baseline", "cand_1")
        left, right = (a, b) if rng.random() < 0.5 else (b, a)
        pairs.append(
            {
                "n": n,
                "prompt": p["prompt"],
                "left": cands[int(left[1][-1])][n],
                "right": cands[int(right[1][-1])][n],
                "key": {"left": left[0], "right": right[0]},
                "scores": {"rerank": scores[winner], "baseline": scores["cand_1"], "all": scores},
            }
        )
    Path(args.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in pairs))
    print(f"{len(prompts)} prompts, {len(pairs)} pairs, {unchanged} where the first sample already won")


if __name__ == "__main__":
    main()
