#!/usr/bin/env bash
# T3: every arm for both domains, on two generator tracks.
#   frontier    local Claude CLI, free
#   openweights DeepSeek V4.1 Flash through the HF router, paid per token
set -uo pipefail
cd "$(dirname "$0")/../.."
run() { uv run eval/selfcorrection/run_arms.py "$@"; }
for dom in d1 d2; do
  for track in "cli:claude:sonnet|frontier|6|4" "hf:deepseek-ai/DeepSeek-V4.1-Flash|open|24|8"; do
    IFS='|' read -r gen tag workers best <<< "$track"
    for arm in A0 A1 A2 A3; do
      out="eval/selfcorrection/out_${dom}_${arm}_${tag}.jsonl"
      [ -s "$out" ] && { echo "skip $out"; continue; }
      run --domain "$dom" --arm "$arm" --generator "$gen" --split test --limit 120 \
          --workers "$workers" --best-of "$best" --iterations 2 --out "$out"
      # later arms read out_<dom>_A0.jsonl
      [ "$arm" = A0 ] && cp "$out" "eval/selfcorrection/out_${dom}_A0.jsonl"
    done
  done
done
echo "ARMS DONE"
