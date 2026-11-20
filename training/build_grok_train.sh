#!/usr/bin/env bash
# Grok training text, for the family the detector is worst at.
#
# Round 12 catches 48% of Grok's English and 60% of its Italian, against 89-99% for GPT
# and Claude. It has never seen a Grok document: all 297 we hold are held-out sets, built
# to measure with. A family the training data does not contain is a family the detector
# does not know, and Grok is now the worst number in the project by twenty points.
#
# Sources are drawn from train AND val and exclude every frozen id, so a tenth of what
# comes back reaches validation - where `calibrate.py` needs generated text to fit a
# threshold against - and none of it touches the gate.
#
# Worst languages first: whatever a rate limit cuts short, the most damaged language is
# already done.
set -u
cd "$(dirname "$0")/.."
OUT=training/runs/v1/frontier13
LANGS="${BOTEST_LANGS:-en it pl tr pt nl es de fr}"
for lang in $LANGS; do
  src="$OUT/sources/$lang.jsonl"
  out="$OUT/grok_$lang.jsonl"
  [ -s "$src" ] || { echo "== $lang: no sources"; continue; }
  want=$(wc -l < "$src")
  have=$( [ -f "$out" ] && wc -l < "$out" || echo 0 )
  [ "$have" -ge "$want" ] && { echo "== grok $lang: already $have"; continue; }
  echo "== grok $lang: $want sources, $have done, $(date '+%H:%M')"
  (cd training && uv run python -m botest_training.gen \
     --mode mirror --backend cli --models "grok:grok-4.6" \
     --input "runs/v1/frontier13/sources/$lang.jsonl" --lang "$lang" \
     --limit "$want" --prompt-set train --workers 2 --cli-timeout 240 \
     --out "../$out" 2>&1 | tail -2)
  got=$( [ -f "$out" ] && wc -l < "$out" || echo 0 )
  echo "== grok $lang: $got docs $(date '+%H:%M')"
  [ "$got" -eq 0 ] && { echo "== grok: nothing kept for $lang, stopping (resume later)"; break; }
done
echo "== grok training text done $(date '+%H:%M')"
