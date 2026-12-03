#!/usr/bin/env python3
"""Separation independent of the colour cuts: AUROC of grade_score, human email against each
generated set, per server. Shows whether a round separates better or only moved its cuts.

    python eval/realuse/auroc.py r12=http://127.0.0.1:8178 r17=http://127.0.0.1:8177 r18=http://127.0.0.1:8179
"""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
SETS = ["human_email", "gen", "notes", "thread"]

def score(url, text):
    req = urllib.request.Request(url + "/score", data=json.dumps({"text": text}).encode(),
                                 headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["doc"].get("grade_score") or 0.0

def auroc(neg, pos):
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

servers = dict(a.split("=", 1) for a in sys.argv[1:])
data = {s: [json.loads(l)["text"] for l in open(f"fixtures/realuse/{s}.jsonl")] for s in SETS}
def run(url):
    return {s: [score(url, t) for t in ts] for s, ts in data.items()}
with ThreadPoolExecutor(len(servers)) as ex:
    res = dict(zip(servers, ex.map(run, servers.values())))
print(f"{'AUROC vs human email':<22}" + "".join(f"{n:>8}" for n in servers))
for s in SETS[1:]:
    print(f"{s:<22}" + "".join(f"{auroc(res[n]['human_email'], res[n][s]):>8.3f}" for n in servers))
json.dump(res, open("/private/tmp/claude-501/-Users-frane-workspace-bloatclearing/12a0872b-b827-4166-9ecc-a97186bc8e57/scratchpad/r18e/realuse_scores.json", "w"))
