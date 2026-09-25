#!/usr/bin/env bash
# Score every arm and the human references with both frozen detectors.
set -uo pipefail
cd "$(dirname "$0")/../.."
S=eval/selfcorrection
for dom in d1 d2; do
  python3 - "$dom" <<'PY'
import json,sys
d=sys.argv[1]
rows=[json.loads(l) for l in open(f"eval/selfcorrection/tasks_{d}.jsonl")]
test=[r for r in rows if r["split"]=="test"]
with open(f"eval/selfcorrection/human_{d}.jsonl","w") as f:
    for r in test: f.write(json.dumps({"id":r["id"],"text":r["reference"],"domain":r["domain"]},ensure_ascii=False)+"\n")
PY
  for f in "human_$dom" $(for t in frontier open; do for a in A0 A1 A2 A3; do echo "${dom}_${a}_${t}"; done; done); do
    src="$S/out_$f.jsonl"; [ "$f" = "human_$dom" ] && src="$S/human_$dom.jsonl"
    [ -s "$src" ] || { echo "missing $src"; continue; }
    st="$S/style_$dom.json"
    uv run --with scikit-learn --with numpy $S/style_detector.py score --model "$st" --texts "$src" > "$S/tmp_style.jsonl"
    uv run --with torch --with transformers --with numpy $S/binoculars.py --texts "$src" --out "$S/tmp_bino.jsonl" >/dev/null
    python3 - "$f" "$dom" <<'PY'
import json,sys
f,d=sys.argv[1],sys.argv[2]
S="eval/selfcorrection"
style={json.loads(l)["id"]:json.loads(l) for l in open(f"{S}/tmp_style.jsonl")}
bino={json.loads(l)["id"]:json.loads(l) for l in open(f"{S}/tmp_bino.jsonl")}
src=f"{S}/out_{f}.jsonl" if not f.startswith("human_") else f"{S}/{f}.jsonl"
out=f"{S}/scored_{f}.jsonl" if not f.startswith("human_") else f"{S}/scored_human_{d}.jsonl"
with open(out,"w") as o:
    for l in open(src):
        r=json.loads(l); i=r["id"]
        o.write(json.dumps({"id":i,"arm":r.get("arm","H"),"our_score":r.get("our_score"),
                            "style_logit":style.get(i,{}).get("style_logit"),
                            "binoculars":bino.get(i,{}).get("binoculars")})+"\n")
print("scored", out)
PY
  done
done
echo "SCORING DONE"
