#!/usr/bin/env bash
# Claude training data for every shipping language, so the detector learns the models
# people actually use instead of eleven open-weights generators.
#
# Measured before this: round 11 catches 90% of open-weights German and 79% of Claude
# German; 79% against 61% in English. Seven languages have no frontier text at all.
# Target is a 10% frontier share of each language's generated rows.
set -u
cd "$(dirname "$0")"
declare -A WANT=( [en]=5584 [de]=3598 [es]=1552 [fr]=1308 [it]=1321 [nl]=1402 [pl]=1373 [pt]=1368 [tr]=1377 )
mkdir -p runs/v1/frontier11/train
for lang in de en es fr it nl pl pt tr; do
  want=${WANT[$lang]}
  # Split across the registers that matter: half mirrored from real documents, the rest
  # social and mail, which is where the corpus had no frontier text in any language.
  for spec in "mirror:$((want/2)):runs/v1/lang/$lang/data/train.jsonl" \
              "social:$((want/4)):runs/v1/topics/$lang.jsonl" \
              "mail:$((want/4)):runs/v1/topics/$lang.jsonl"; do
    mode="${spec%%:*}"; rest="${spec#*:}"; n="${rest%%:*}"; src="${rest#*:}"
    out="runs/v1/frontier11/train/${mode}_${lang}.jsonl"
    [ -f "$src" ] || { echo "== $lang $mode: no source"; continue; }
    have=$( [ -f "$out" ] && wc -l < "$out" || echo 0 )
    [ "$have" -ge "$n" ] && { echo "== $lang $mode: have $have"; continue; }
    uv run python -m botest_training.gen --mode "$mode" --backend cli \
      --models "claude:sonnet" --input "$src" --lang "$lang" --limit "$n" \
      --styles all --out "$out" 2>&1 | tail -1
    echo "== $lang $mode: $( [ -f "$out" ] && wc -l < "$out" || echo 0 )/$n  $(date +%H:%M)"
  done
done
echo "== frontier training data done $(date +%H:%M)"
