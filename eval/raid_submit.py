# /// script
# requires-python = ">=3.11"
# dependencies = ["datasets>=3.0", "huggingface_hub>=0.30", "pyarrow"]
# ///
"""Score the RAID test split with the shipped binary and write a submission file.

RAID keeps the labels for its test split and scores submissions itself, so nothing here
computes an accuracy: it produces one score per document and a description of the score
distribution, and that is all it can honestly produce.

RAID's own train split is part of this project's training data. That makes any number
the benchmark returns an optimistic one - the generators, the domains and the prompt
shapes are all seen data - and the note saying so is written into the submission file
rather than left to a reader.

    uv run eval/raid_submit.py --model-dir training/runs/v1/r7/model

Writes `predictions.json` (id and score per document, with the note) and `summary.md`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "src"))

from botest_training.sources import raid_test  # noqa: E402

NOTE = (
    "This detector was trained on RAID's train split. Its generators, domains and "
    "prompt shapes are therefore all seen data, and any score the benchmark returns is "
    "an upper bound on what it would do on an unfamiliar one. The project's own "
    "held-out set (eval/HELDOUT.md) uses generator families that produced no training "
    "data at all; that is the number to compare against other work."
)


def score_all(binary: Path, model_dir: Path, calibration: Path, rows: list[dict], work: Path) -> dict[str, float]:
    """One process for the whole set: botest-eval loads the model once and dumps a row
    per document. A process per document would spend its life loading weights."""
    work.mkdir(parents=True, exist_ok=True)
    data, dump = work / "raid_test.jsonl", work / "raid_test.csv"
    with data.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    subprocess.run(
        [str(binary), "--data", str(data), "--model-dir", str(model_dir),
         "--calibration", str(calibration), "--dump", str(dump)],
        check=True, stdout=subprocess.DEVNULL,
    )
    scored: dict[str, float] = {}
    with dump.open() as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(",")
            if parts[5]:
                scored[parts[0]] = float(parts[5])
    return scored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--calibration", type=Path, default=None)
    ap.add_argument("--binary", type=Path, default=REPO / "target/release/botest-eval")
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--out", type=Path, default=REPO / "eval/runs/raid")
    args = ap.parse_args()
    calibration = args.calibration or (args.model_dir / "calibration.json")

    rows = list(raid_test(args.limit, 0))
    print(f"{len(rows)} RAID test documents", file=sys.stderr)
    t0 = time.time()
    scored = score_all(args.binary, args.model_dir, calibration, rows, args.out)
    wall = time.time() - t0

    # The directory is called "model"; the name is in its manifest.
    manifest = (args.model_dir / "model.toml").read_text() if (args.model_dir / "model.toml").exists() else ""
    name = next((l.split('"')[1] for l in manifest.splitlines() if l.startswith("name =")), args.model_dir.name)

    preds = [{"id": r["id"].removeprefix("raidtest-"), "score": scored[r["id"]]}
             for r in rows if r["id"] in scored]
    (args.out / "predictions.json").write_text(
        json.dumps({"note": NOTE, "model": name, "predictions": preds}, indent=1)
    )

    values = [p["score"] for p in preds]
    refused = len(rows) - len(preds)
    buckets = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.01]
    lines = [
        "# RAID test split\n",
        NOTE + "\n",
        f"Model {name}. Scored {len(preds)} of {len(rows)} documents in "
        f"{wall:.0f}s; {refused} came back with no verdict, which for this set means they "
        f"fall under the length floor. RAID keeps the labels, so there is no accuracy "
        f"here to report: the distribution below is the whole of what this run can say.\n",
        f"Median score {statistics.median(values):.3f}, mean {statistics.fmean(values):.3f}.\n",
        "| score | documents |",
        "|---|---|",
    ]
    for lo, hi in zip(buckets, buckets[1:]):
        n = sum(1 for v in values if lo <= v < hi)
        lines.append(f"| {lo:.2f} to {min(hi, 1.0):.2f} | {n} ({n / max(len(values), 1):.1%}) |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
