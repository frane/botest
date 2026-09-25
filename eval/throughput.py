# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""How fast the shipped binary scores documents on this machine, and what it costs in
memory. Numbers for the README, measured rather than guessed.

    uv run eval/throughput.py --model-dir training/runs/v1/r5/model --docs 200

It reports median and p95 per document, documents per second, peak resident memory and
the exact precision string the binary reports, because "q8_0" and "q8_0 except the
feed-forward" are different machines' worth of work. Run it on an otherwise idle
machine: anything else running shows up in these numbers.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HELDOUT = REPO / "training/runs/v1/heldout/test.jsonl"


def load(docs: int) -> list[dict]:
    rows = []
    with HELDOUT.open() as f:
        for line in f:
            r = json.loads(line)
            if r["lang"] != "en":
                continue
            rows.append({"id": r["id"], "lang": "en", "label": r["label"], "domain": r["domain"], "text": r["text"]})
            if len(rows) >= docs:
                return rows
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--calibration", type=Path, default=None)
    ap.add_argument("--docs", type=int, default=200)
    ap.add_argument("--eval-binary", type=Path, default=REPO / "target/release/botest-eval")
    ap.add_argument("--binary", type=Path, default=REPO / "target/release/botest")
    args = ap.parse_args()
    calibration = args.calibration or (args.model_dir / "calibration.json")

    rows = load(args.docs)
    words = statistics.fmean(len(r["text"].split()) for r in rows)
    tmp = REPO / "eval/runs/throughput"
    tmp.mkdir(parents=True, exist_ok=True)
    data = tmp / "sample.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))

    # What precision actually ran, from the binary itself.
    probe = subprocess.run(
        [str(args.binary), "score", "--lang", "en", "--model-dir", str(args.model_dir),
         "--calibration", str(calibration)],
        input=rows[0]["text"], capture_output=True, text=True, check=True,
    )
    model = json.loads(probe.stdout)["model"]

    t0 = time.time()
    proc = subprocess.run(
        ["/usr/bin/time", "-l", str(args.eval_binary), "--data", str(data),
         "--model-dir", str(args.model_dir), "--calibration", str(calibration)],
        capture_output=True, text=True,
    )
    wall = time.time() - t0
    rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    timing = re.search(r"full score.*?\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", proc.stdout)

    print(f"# Throughput, {platform.platform()}\n")
    print(f"- model: {model['name']}, precision {model['quant']}")
    print(f"- documents: {len(rows)}, mean {words:.0f} words")
    print(f"- wall time: {wall:.1f}s, {len(rows) / wall:.2f} documents per second")
    if timing:
        print(f"- per document: median {timing.group(1)} ms, p95 {timing.group(2)} ms")
    if rss:
        print(f"- peak resident memory: {int(rss.group(1)) / 1e9:.2f} GB")
    weights = args.model_dir / "model.safetensors"
    tok = args.model_dir / "tokenizer.json"
    if weights.exists():
        print(f"- on disk: {weights.stat().st_size / 1e6:.0f} MB of weights plus "
              f"{tok.stat().st_size / 1e6:.0f} MB of tokeniser")
    print("\nRun on an otherwise idle machine; anything else running shows up here.")
    if proc.returncode != 0:
        print(f"\nthe run exited {proc.returncode}", file=sys.stderr)


if __name__ == "__main__":
    main()
