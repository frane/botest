#!/usr/bin/env sh
# Every number a round is judged on, from one command.
#
#   eval/round.sh r6 [outdir]
#
# Runs the frozen held-out set and the frozen attacked held-out set through the
# shipped Rust path with that round's model and calibration, keeps a per-document
# dump of each, and computes the true-positive rate at the operating point fixed on
# clean human text. Nothing here samples or truncates: the gates are on the whole
# frozen sets or they are not gates.
set -eu
cd "$(dirname "$0")/.."

ROUND="${1:?usage: eval/round.sh <round> [outdir]}"
OUT="${2:-eval/runs/$ROUND}"
MODEL="training/runs/v1/$ROUND/model"
CAL="$MODEL/calibration.json"
CLEAN="training/runs/v1/heldout/test.jsonl"
ATTACKED="training/runs/v1/heldout/test_attacked.jsonl"

[ -d "$MODEL" ] || { echo "no model at $MODEL" >&2; exit 1; }
mkdir -p "$OUT"
cargo build --release -q -p botest-eval

for set in clean attacked; do
  data=$CLEAN
  [ "$set" = attacked ] && data=$ATTACKED
  echo "== $ROUND $set" >&2
  ./target/release/botest-eval --model-dir "$MODEL" --calibration "$CAL" \
    --data "$data" --gates --dump "$OUT/$set.csv" > "$OUT/$set.md" &
done
wait

uv run eval/tpr_at_fpr.py --clean "$OUT/clean.csv" --attacked "$OUT/attacked.csv" \
  --label "$ROUND" > "$OUT/tpr.md"

echo
cat "$OUT/tpr.md"
echo
echo "tables: $OUT/clean.md and $OUT/attacked.md"
