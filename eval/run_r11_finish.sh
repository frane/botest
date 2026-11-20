#!/usr/bin/env bash
# Finish round 11: score the frozen enquiry sets, then re-score validation and fit the
# thresholds into the model's own calibration.json.
#
# Outputs go in the repository, not a scratch directory. The round 11 thresholds were
# fitted once already and lost with a temp wipe, which left nine gate reports whose
# operating point could not be reproduced.
set -u
cd "$(dirname "$0")/.."
M=training/runs/v1/r11/model
mkdir -p eval/runs/r11/enquiry

# Enquiry first: small, and it is the bar this round exists for. Scores are dumped, so
# recall at the fitted threshold can be computed afterwards without re-running.
for lang in en de es fr it nl pl pt tr; do
  d="training/runs/v1/registers11/heldout/$lang.jsonl"
  [ -f "$d" ] || continue
  [ -s "eval/runs/r11/enquiry/$lang.csv" ] && { echo "== enquiry $lang: done"; continue; }
  ./target/release/botest-eval --model-dir "$M" --calibration "$M/calibration.json" \
    --data "$d" --dump "eval/runs/r11/enquiry/$lang.csv" \
    > "eval/runs/r11/enquiry/$lang.md" 2> "eval/runs/r11/enquiry/$lang.err"
  echo "== enquiry $lang: $(wc -l < eval/runs/r11/enquiry/$lang.csv) rows $(date +%H:%M)"
done

# Then validation, for the thresholds.
if [ ! -s eval/runs/r11/val_human.csv ]; then
  ./target/release/botest-eval --model-dir "$M" --calibration "$M/calibration.json" \
    --data training/runs/v1/chat/val_human_sample.jsonl \
    --dump eval/runs/r11/val_human.csv > eval/runs/r11/val.md 2> eval/runs/r11/val.err
  echo "== validation: $(wc -l < eval/runs/r11/val_human.csv) rows $(date +%H:%M)"
fi
uv run training/fit_thresholds.py eval/runs/r11/val_human.csv "$M/calibration.json" --write
echo "== r11 finish done $(date +%H:%M)"
