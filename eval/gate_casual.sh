#!/usr/bin/env bash
# The casual-register gate: the two bars round 10 was built to move.
#
#   eval/gate_casual.sh training/runs/v1/r10/model eval/runs/r10
#
# The held-out sets in training/runs/v1/casual/heldout are frozen and are NOT the sets
# gates_langs.sh scores. Those are published prose - encyclopaedia leads, news reports,
# legal articles, novels. A detector measured only on those says nothing about the thing
# most people actually paste, which is a post, a comment or an email. The two bars, both
# registered before the data existed:
#
#   casual human false positives    <= 5% per language
#   social generated caught         >= 0.80 per language
#
# `mail` generated rows are scored and reported beside `social` but are not a bar: the
# registered bar names social only, and the fence-email case says mail is the harder half.
#
# Three languages have no casual set - ja, ru, zh - because the casual corpus was built
# for the ten Latin-script languages that round 9 shipped. They are skipped by absence,
# not by a filter, so adding a set is all it takes to gate them.
set -u
cd "$(dirname "$0")/.."

MODEL="${1:?usage: eval/gate_casual.sh <model dir> [out dir]}"
OUT="${2:-eval/runs/$(basename "$(dirname "$MODEL")")}"
CAL="${BOTEST_CAL:-$MODEL/calibration.json}"
mkdir -p "$OUT/casual"

# Same single-instance discipline as gates_langs.sh, and for the same reason: two runs
# sharing a dump path interleave their rows and the result reads like a truncated file.
LOCK="$OUT/casual/.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  held=$(cat "$LOCK/pid" 2>/dev/null || echo "")
  if [ -n "$held" ] && kill -0 "$held" 2>/dev/null; then
    echo "pid $held is already running this; wait for it or stop it" >&2
    exit 1
  fi
  echo "taking over a stale lock from pid ${held:-unknown}" >&2
  rm -rf "$LOCK"; mkdir "$LOCK"
fi
echo $$ > "$LOCK/pid"
child=""
cleanup() { rm -rf "$LOCK"; }
stop() { [ -n "$child" ] && kill "$child" 2>/dev/null; cleanup; echo "stopped" >&2; exit 130; }
trap cleanup EXIT
trap stop INT TERM

LANGS=$(python3 -c "
import json,sys
print(' '.join(sorted(json.load(open('$MODEL/model.toml'.replace('model.toml','calibration.json')))['languages'])))
")

for lang in $LANGS; do
  d="training/runs/v1/casual/heldout/$lang.jsonl"
  if [ ! -f "$d" ]; then
    echo "== $lang: no casual held-out set" >&2
    continue
  fi
  rm -f "$OUT/casual/$lang.csv"
  start=$(date +%s)
  ./target/release/botest-eval --model-dir "$MODEL" --calibration "$CAL" \
    --data "$d" --dump "$OUT/casual/$lang.csv" > "$OUT/casual/$lang.md" 2> "$OUT/casual/$lang.err" &
  child=$!
  wait "$child" || echo "== $lang: eval failed, see $OUT/casual/$lang.err" >&2
  child=""
  echo "== $lang done in $(( $(date +%s) - start ))s" >&2
done

python3 eval/gate_casual_report.py "$OUT/casual" "$CAL" | tee "$OUT/casual/REPORT.md"
