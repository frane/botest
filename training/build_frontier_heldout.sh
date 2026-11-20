#!/usr/bin/env bash
# Claude-written held-out sets for the seven languages that have no frontier text at all.
#
# Round 11 catches 90.3% of open-weights German and 79% of Claude German; English is
# 79% against 61%. Those two are the only languages with any frontier training data
# (2.8% and 3.1%). The other seven have none, so their published recall figures are
# measurements of eleven open-weights generators and say nothing about what people
# actually paste. These sets are the baseline to measure against.
set -u
cd "$(dirname "$0")/.."
mkdir -p training/runs/v1/frontier11
for lang in es fr it nl pl pt tr; do
  out="training/runs/v1/frontier11/claude_${lang}_heldout.jsonl"
  [ -s "$out" ] && { echo "== $lang: already $(wc -l < "$out")"; continue; }
  src="/tmp/mirror_src_$lang.jsonl"
  training/.venv/bin/python - "$lang" "$src" <<'PY'
import json,random,sys,collections
lang,out=sys.argv[1],sys.argv[2]
rows=[json.loads(l) for l in open(f"training/runs/v1/lang/{lang}/heldout/test.jsonl")]
hum=[r for r in rows if r.get("label")=="human" and 60<=len(r["text"].split())<=400]
random.Random(7).shuffle(hum)
pick=[];per=collections.Counter()
for r in hum:
    d=r.get("domain")
    if per[d]<30: pick.append(r);per[d]+=1
    if len(pick)>=150: break
open(out,"w").write("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in pick))
print(f"{lang}: {len(pick)} sources {dict(per)}", flush=True)
PY
  (cd training && uv run python -m botest_training.gen --mode mirror --backend cli \
     --models "claude:sonnet" --input "$src" --lang "$lang" --limit 150 \
     --prompt-set heldout --out "runs/v1/frontier11/claude_${lang}_heldout.jsonl" 2>&1 | tail -1)
  echo "== $lang: $( [ -f "$out" ] && wc -l < "$out" || echo 0 ) docs $(date +%H:%M)"
done
echo "== frontier held-out done $(date +%H:%M)"
