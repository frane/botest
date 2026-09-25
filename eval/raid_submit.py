# /// script
# requires-python = ">=3.11"
# dependencies = ["datasets>=3.0", "huggingface_hub>=0.30", "pyarrow"]
# ///
"""Score the RAID test split with the shipped binary and write a submission file.

RAID's own train split is part of this project's training data. That makes every
number produced here an optimistic one: the generators, the domains and the prompt
shapes are all familiar to the model. The submission is made anyway, because a
benchmark entry that names its own contamination is more use than none, and the
disclosure is written into the output file itself rather than left to a reader.

    uv run eval/raid_submit.py --model-dir training/runs/v1/r5/model --out eval/runs/raid/

Writes:
    predictions.json   one score per RAID id, their format
    summary.md         accuracy by attack and domain, with the contamination note
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "src"))

from botest_training.sources import raid_test  # noqa: E402

NOTE = (
    "This detector was trained on RAID's train split. Its generators, domains and "
    "prompt shapes are therefore all seen data, and these numbers are an upper bound "
    "on what it would do on an unfamiliar benchmark. The project's own held-out set "
    "(eval/HELDOUT.md) uses generator families that produced no training data at all; "
    "that is the number to compare against other work."
)


def score_many(binary: Path, model_dir: Path, calibration: Path, rows: list[dict], work: Path) -> list[float | None]:
    """Score every row in one process, through the same binary the gates run on.

    botest-eval loads the model once and writes one row per document, which is the
    difference between minutes and hours: a process per document would spend all of its
    time loading 537 MB of weights.
    """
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
    scored = {}
    with dump.open() as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(",")
            scored[parts[0]] = float(parts[5]) if parts[5] else None
    return [scored.get(r["id"]) for r in rows]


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
    scores = score_many(args.binary, args.model_dir, calibration, rows, args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    preds = [
        {"id": r["id"].removeprefix("raidtest-"), "score": s}
        for r, s in zip(rows, scores)
        if s is not None
    ]
    (args.out / "predictions.json").write_text(json.dumps({"note": NOTE, "predictions": preds}, indent=1))

    # Accuracy at the operating point that holds 5% false positives on this set's own
    # human rows, which is the same rule the rest of the evaluation uses.
    human = sorted((s for r, s in zip(rows, scores) if s is not None and r["label"] == "human"), reverse=True)
    k = int(len(human) * 0.05)
    t = human[k - 1] + 1e-9 if k else 1.1
    by: dict[tuple[str, str], list[int]] = {}
    for r, s in zip(rows, scores):
        if s is None:
            continue
        key = (r["source"].split("/", 1)[-1], r["domain"])
        cell = by.setdefault(key, [0, 0, 0, 0])
        if r["label"] == "human":
            cell[0] += 1
            cell[1] += s >= t
        else:
            cell[2] += 1
            cell[3] += s >= t
    lines = [
        "# RAID test split\n",
        NOTE + "\n",
        f"Documents scored: {len(preds)} of {len(rows)}. Threshold {t:.3f}, "
        f"fixed at 5% false positives on this set's human rows. "
        f"Wall time {time.time() - t0:.0f}s.\n",
        "| attack | domain | human flagged | generated caught |",
        "|---|---|---|---|",
    ]
    for (attack, domain), (n_h, f_h, n_a, f_a) in sorted(by.items()):
        lines.append(
            f"| {attack} | {domain} | {f_h}/{n_h} = {f_h / max(n_h, 1):.1%} | "
            f"{f_a}/{n_a} = {f_a / max(n_a, 1):.1%} |"
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
