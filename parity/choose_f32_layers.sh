#!/usr/bin/env sh
# Which layers a model may run quantised, measured rather than assumed.
#
#   parity/choose_f32_layers.sh training/runs/v1/r7/model
#
# Q8_0 rounding moves a trained model's scores by an amount that is a property of that
# model: round 5 moved by 0.032 with the feed-forward output in f32, round 6 by 0.093
# with the same list. This prints the drift for each candidate exception list against
# the bound in parity/tolerance.toml, so `f32_layers` in model.toml can be set from a
# measurement. The first list that clears the bound is the one to ship; keep the list
# structural (a whole block) rather than picking the layers that happen to help on the
# nine reference texts.
set -eu
cd "$(dirname "$0")/.."

MODEL="${1:?usage: parity/choose_f32_layers.sh <model dir>}"
MODEL="$(cd "$MODEL" && pwd)"

# The committed references belong to the untrained export CI uses. This script needs
# references for the model being measured, so it borrows the files and puts the
# originals back on the way out, however it exits.
trap 'git checkout -- parity/reference_f32.jsonl parity/reference_q8w.jsonl 2>/dev/null || true' EXIT INT TERM

echo "PyTorch references for $MODEL" >&2
( cd training && uv run python ../parity/make_reference_f32.py "$MODEL" > ../parity/reference_f32.jsonl )
( cd training && uv run python ../parity/make_reference_q8w.py "$MODEL" > ../parity/reference_q8w.jsonl )

for list in "head.dense" "head.dense,mlp.Wo" "head.dense,mlp.Wo,mlp.Wi" "head.dense,mlp,attn"; do
  printf "%-40s " "$list"
  BOTEST_F32_LAYERS="$list" BOTEST_CANDLE_DIR="$MODEL" BOTEST_REQUIRE_CANDLE_PARITY=1 \
    cargo test --release -q -p botest-core --test parity candle::q8_candle_matches_f32 -- --nocapture 2>&1 |
    grep "prob diff" | awk '{print $NF}' | sort -g | tail -1
done

echo >&2
echo "Bound: $(grep -A2 'q8_vs_f32' parity/tolerance.toml | grep max_abs_prob)" >&2
echo "Set f32_layers in the model's model.toml to the first list that clears it," >&2
echo "and record the numbers in DEPENDENCIES.md." >&2
