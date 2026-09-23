#!/usr/bin/env bash
# Five independent samples per prompt through the local Claude CLI, for the blind
# acceptance test. Free: covered by the local subscription.
set -uo pipefail
cd "$(dirname "$0")"
for k in 1 2 3 4 5; do
  python3 - "$k" <<'PY' &
import json, subprocess, sys, concurrent.futures as cf
k = sys.argv[1]
rows = [json.loads(l) for l in open("prompts.jsonl")]
have = {}
try:
    have = {json.loads(l)["n"]: json.loads(l) for l in open(f"cand_{k}.jsonl")}
except FileNotFoundError:
    pass
todo = [r for r in rows if r["n"] not in have]
def one(r):
    p = subprocess.run(["claude", "-p", "--model", "sonnet", r["prompt"] + " Return only the paragraph."],
                       capture_output=True, text=True, timeout=300)
    return {"n": r["n"], "text": " ".join(p.stdout.split())} if p.returncode == 0 and p.stdout.strip() else None
out = list(have.values())
with cf.ThreadPoolExecutor(4) as ex:
    for res in ex.map(one, todo):
        if res: out.append(res)
out.sort(key=lambda r: r["n"])
with open(f"cand_{k}.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"cand_{k}: {len(out)} rows", file=sys.stderr)
PY
done
wait
echo "CANDIDATES DONE"
