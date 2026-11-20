#!/usr/bin/env bash
# Catch rate per generator family, on the frozen per-family held-out sets.
#
#   eval/gates_families.sh training/runs/v1/r12/model-fp16 eval/runs/r12-fp16
#
# These sets hold generated documents only: one family, one language, no human rows. So
# they cannot carry their own operating point, and the threshold has to come from
# somewhere else — the same language's clean human held-out documents, at 5% false
# positives, which is the threshold the gate table already publishes. Applying one set's
# threshold to another set's scores is the exact operation that produced wrong numbers in
# this project before, and it is sound here only because the two sets are the same
# language under the same model and the borrowing is stated in the table. That is why
# this script writes dumps and nothing else: the arithmetic lives in make_eval_md.py,
# beside the gate dump whose threshold it reads.
#
# A family with an empty file is skipped rather than reported as zero. Grok's Turkish set
# is empty because the xAI balance ran out, and "no documents" and "caught none" are not
# the same statement.
set -u
cd "$(dirname "$0")/.."

MODEL="${1:?usage: eval/gates_families.sh <model dir> [out dir]}"
OUT="${2:-eval/runs/$(basename "$(dirname "$MODEL")")}"
SETS=training/runs/v1/frontier_fam/heldout

BIN=./target/release/botest-eval
[ -x "$BIN" ] || { echo "build it first: cargo build --release -p botest-eval --features candle" >&2; exit 1; }

LANGS=$(sed -n 's/^languages *= *//p' "$MODEL/model.toml" | tr -d '[]" ' | tr ',' ' ')
mkdir -p "$OUT/fam"

for f in "$SETS"/*_heldout.jsonl; do
  base=$(basename "$f" _heldout.jsonl)
  fam=${base%_*}
  lang=${base##*_}
  case " $LANGS " in *" $lang "*) ;; *)
    echo "== $fam $lang: the model does not cover $lang" >&2; continue ;;
  esac
  if [ ! -s "$f" ]; then
    echo "== $fam $lang: no documents" >&2
    continue
  fi
  n=$(wc -l < "$f" | tr -d ' ')
  echo "== $fam $lang: $n documents" >&2
  "$BIN" --model-dir "$MODEL" --calibration "$MODEL/calibration.json" \
    --data "$f" --dump "$OUT/fam/${fam}_${lang}.csv" > "$OUT/fam/${fam}_${lang}.md" 2>"$OUT/fam/${fam}_${lang}.err" \
    || echo "   failed; see $OUT/fam/${fam}_${lang}.err" >&2
done
echo "== dumps in $OUT/fam; build the table with eval/make_eval_md.py" >&2
