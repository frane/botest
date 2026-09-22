# /// script
# requires-python = ">=3.11"
# ///
"""Unblinds the ratings from the Blind Pairs page against pairs.jsonl.

Export the page's `ratings` collection to a directory of JSON files (one per
pair, named <pair id>.json), then:  uv run eval/preference/unblind.py <dir>

Decision rule from the spec: rerank passes the stage 1 gate when the rerank
winner is preferred more often than the first sample and is not flagged as
wrong or off task more often.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    key = {f"p{json.loads(l)['n']:02d}": json.loads(l)["key"] for l in (HERE / "pairs.jsonl").read_text().splitlines()}
    wins = {"rerank": 0, "baseline": 0, "same": 0}
    bad = {"rerank": 0, "baseline": 0}
    rated = 0
    for f in sorted(Path(sys.argv[1]).rglob("*.json")):
        r = json.loads(f.read_text())
        r = r.get("data", r)
        pid = r.get("pair") or f.stem
        if pid not in key or "choice" not in r:
            continue
        rated += 1
        k = key[pid]
        wins["same" if r["choice"] == "same" else k[r["choice"]]] += 1
        for side in ("left", "right"):
            if r.get(f"bad_{side}"):
                bad[k[side]] += 1
    print(f"rated {rated} of {len(key)} pairs")
    print(f"preferred: rerank winner {wins['rerank']}, first sample {wins['baseline']}, same {wins['same']}")
    print(f"flagged wrong or off task: rerank winner {bad['rerank']}, first sample {bad['baseline']}")
    passed = wins["rerank"] > wins["baseline"] and bad["rerank"] <= bad["baseline"]
    print("gate:", "pass, train (slice 2)" if passed else "fail, stop before spending on a model")


if __name__ == "__main__":
    main()
