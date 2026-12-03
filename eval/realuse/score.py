#!/usr/bin/env python3
"""Score the real-use texts through running `botest serve` instances and report how many are caught.

Caught = the whole text is coloured (orange or red); red = graded AI. On a human set
(label "human") the same column is the false-positive rate. The colour cuts
are the shipped ones, fitted so that about 3% of held-out human texts are coloured, so
this is the catch rate at the operating point a reader sees.

    python eval/realuse/score.py fixtures/realuse/gen.jsonl r12=http://127.0.0.1:8178 r17=http://127.0.0.1:8177
"""
import collections
import json
import sys
import urllib.request


def score(url: str, text: str) -> dict:
    req = urllib.request.Request(url + "/score", data=json.dumps({"text": text}).encode(),
                                 headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["doc"]


def main() -> None:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    servers = dict(a.split("=", 1) for a in sys.argv[2:])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(servers)) as ex:
        futs = {name: ex.submit(lambda u: [score(u, r["text"]).get("grade") for r in rows], url)
                for name, url in servers.items()}
        res = {name: f.result() for name, f in futs.items()}

    def table(key):
        print(f"\n{key:<12}" + "".join(f"{n+' caught':>13}{n+' red':>10}" for n in servers) + f"{'n':>6}")
        groups = collections.defaultdict(list)
        for i, r in enumerate(rows):
            groups[r.get(key, "-") if key != "all" else "all"].append(i)
        for g, idx in sorted(groups.items()):
            line = f"{g:<12}"
            for n in servers:
                gs = [res[n][i] for i in idx]
                line += f"{sum(x in ('polished', 'ai') for x in gs)/len(gs):>13.0%}{sum(x == 'ai' for x in gs)/len(gs):>10.0%}"
            print(line + f"{len(idx):>6}")

    for key in ("all", "instruction", "lang", "model", "scenario", "source"):
        if key == "all" or any(key in r for r in rows):
            table(key)


if __name__ == "__main__":
    main()
