# /// script
# requires-python = ">=3.11"
# ///
"""Freeze an attacked copy of the held-out set: same documents, surface attacks with a
fixed seed. Written once and then treated as frozen, like the held-out set itself.

    uv run training/make_attacked_heldout.py
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from botest_training.attacks import apply, sample_attacks  # noqa: E402

SRC = Path(__file__).parent / "runs/v1/heldout/test.jsonl"
OUT = Path(__file__).parent / "runs/v1/heldout/test_attacked.jsonl"
SEED = 606


def main() -> None:
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    out, counts = [], {}
    for r in rows:
        names = sample_attacks(rng, p=1.0, max_n=2)  # every document is attacked in this set
        text, applied = apply(r["text"], rng, names)
        counts[",".join(applied)] = counts.get(",".join(applied), 0) + 1
        out.append({**r, "text": text, "attacks": applied, "attack_seed": SEED})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"wrote {len(out)} attacked documents to {OUT}")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k or '(none)'}: {v}")


if __name__ == "__main__":
    main()
