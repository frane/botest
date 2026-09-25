# /// script
# requires-python = ">=3.11"
# ///
"""Benchmark a hosted zero-shot decision model on our held-out documents.

Method being measured: one call to a closed decision model that answers "does this
read as low-effort filler" with a document verdict and a probability. No spans, no
calibration on text, no training on this task. It is a reference point for what an
untrained judge achieves on the document question, not a competitor comparison, and
the repository names it by method only.

Respects the published limit of 10 answers per 15 minutes per IP and the 5,000
character cap, so a run of 40 documents takes about an hour.

    uv run eval/zeroshot_judge.py --n 40 --out eval/zeroshot_judge.json
"""

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://is-it-ai-slop.app.mintapis.com/api/answer"  # script config only
HERE = Path(__file__).parent
SECONDS_PER_CALL = 150  # the published limit is 10 per 15 minutes; 95s still drew 429s
BACKOFF_SECONDS = 420  # after a 429, wait out most of a window
MAX_CHARS = 5000


def ask(text: str) -> dict:
    body = json.dumps({"text": text[:MAX_CHARS]}).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += sum(1 for k in range(i, j) if allv[k][1]) * avg
        i = j
    n_p, n_n = len(pos), len(neg)
    return (rank_sum - n_p * (n_p + 1) / 2) / (n_p * n_n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="documents in total, split evenly between labels")
    ap.add_argument("--data", default=str(HERE.parent / "fixtures"))
    ap.add_argument("--out", default=str(HERE / "zeroshot_judge.json"))
    args = ap.parse_args()

    fx = Path(args.data)
    rows = []
    for sub, label in (("human", "human"), ("llm", "generated")):
        for lang in ("en",):
            p = fx / sub / f"{lang}.jsonl"
            rows += [{**json.loads(l), "label": label} for l in p.read_text().splitlines()]
    rng = random.Random(5)
    per = args.n // 2
    sample = rng.sample([r for r in rows if r["label"] == "human"], per) + rng.sample(
        [r for r in rows if r["label"] == "generated"], per
    )
    rng.shuffle(sample)

    out_path = Path(args.out)
    done = json.loads(out_path.read_text())["answers"] if out_path.exists() else []
    seen = {a["id"] for a in done}
    for i, r in enumerate(sample):
        if r["id"] in seen:
            continue
        try:
            a = ask(r["text"])
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            wait = BACKOFF_SECONDS if getattr(e, "code", None) == 429 else SECONDS_PER_CALL
            print(f"{r['id']}: {e}, waiting {wait}s", flush=True)
            time.sleep(wait)
            continue
        done.append({"id": r["id"], "label": r["label"], "domain": r["domain"], **a})
        pos = [x["slopProbability"] for x in done if x["label"] == "generated"]
        neg = [x["slopProbability"] for x in done if x["label"] == "human"]
        out_path.write_text(json.dumps({"endpoint_model": a.get("model"), "answers": done}, indent=2))
        print(f"{len(done)}/{len(sample)} {r['id']} {r['label']} -> {a.get('verdict')} p={a.get('slopProbability')}", flush=True)
        if i < len(sample) - 1:
            time.sleep(SECONDS_PER_CALL)

    pos = [x["slopProbability"] for x in done if x["label"] == "generated"]
    neg = [x["slopProbability"] for x in done if x["label"] == "human"]
    calls = len(done)
    flagged_gen = sum(1 for x in done if x["label"] == "generated" and x["verdict"] != "not_slop")
    flagged_hum = sum(1 for x in done if x["label"] == "human" and x["verdict"] != "not_slop")
    print(
        f"\n{calls} documents: AUROC {auroc(pos, neg)}, generated flagged {flagged_gen}/{len(pos)}, "
        f"human flagged {flagged_hum}/{len(neg)}"
    )


if __name__ == "__main__":
    main()
