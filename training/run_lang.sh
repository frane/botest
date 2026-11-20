#!/usr/bin/env bash
# One language's data, end to end: human rows, generated mirrors and polished pairs,
# spliced documents in both directions, and that language's own frozen held-out set.
#
#   run_lang.sh <lang> [mirrors] [polish]
#   DRY=1 run_lang.sh es          # print the job counts and costs, spend nothing
#
# Generators are chosen per language from runs/v1/lang_probe.jsonl: a model that
# answered the probe in the wrong language, or not at all, is not asked again. Costs
# are capped per call with --max-usd, so a wrong estimate stops the run instead of
# emptying the budget.
set -euo pipefail
cd "$(dirname "$0")"

LANG_CODE="${1:?usage: run_lang.sh <lang> [mirrors] [polish]}"
# Cut from 3000 and 1800 after the Spanish pilot: at those counts the round came to
# about 9.40 USD a language, and fourteen of those would be 131, well past the ceiling.
# These fit thirteen more languages into what is left.
MIRRORS="${2:-2100}"
POLISH="${3:-1250}"
DRY="${DRY:-}"
ROOT="runs/v1/lang/$LANG_CODE"
PROBE="runs/v1/lang_probe.jsonl"
# Headroom over the estimate: the run stops at the cap rather than silently going over.
CAP_MIRROR="${CAP_MIRROR:-6}"
CAP_POLISH="${CAP_POLISH:-4}"

models() {  # models that wrote this language in the probe and are still in the list
  python3 - "$1" "$2" "$3" <<'INNER'
import json, sys
lang, path, models_file = sys.argv[1], sys.argv[2], sys.argv[3]
allowed = [m for m in open(models_file).read().strip().split(",") if m]
rows = [json.loads(l) for l in open(path)]
# The probe file keeps every model ever probed, including ones dropped from the
# list since; a language must use the list that is current, or a model removed for
# costing five times the mean comes back through the probe.
names = [r["model"] for r in rows if r["lang"] == lang and r["ok"] and r["model"] in allowed]
if not names:
    sys.exit(f"no generator in {models_file} wrote {lang} in the probe")
print(",".join(dict.fromkeys(names)))
INNER
}

[ -f "$PROBE" ] || { echo "run lang_probe.py first: $PROBE is missing" >&2; exit 1; }
# Stop before starting rather than after overspending. The figure is what this
# language is expected to cost end to end, from the pilot's realised numbers.
uv run budget.py check "$LANG_CODE" "${EXPECT_USD:-6.6}"
TRAIN_MODELS="$(models "$LANG_CODE" "$PROBE" configs/hf_models.txt)"
HELDOUT_MODELS="$(tr -d ' \n' < configs/hf_models_heldout.txt)"
echo "== $LANG_CODE: $(echo "$TRAIN_MODELS" | tr ',' '\n' | wc -l | tr -d ' ') generators for training data" >&2

# Run one generation step and record what it reported spending. gen.py's last line is
# "done: N kept, M failed, $X (cap Y)"; that X is what the provider billed, so it is
# what goes in the ledger rather than the estimate.
run() {
  stage="$1"; shift
  if [ -n "$DRY" ]; then echo "+ $*" >&2; "$@" --dry-run; return; fi
  log="$(mktemp)"
  "$@" 2>&1 | tee "$log" >&2
  # gen.py's own ledger file is cumulative for that output and survives a resume; the
  # line it prints is the same number. budget.py keeps the newest per stage.
  out_file="${*: -1}"   # the --out path is the last argument
  usd="$(cat "$out_file.spend" 2>/dev/null || awk -F'[$ ]' '/^done:|^stopped at cap:/ {for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+\.[0-9]+$/) v = $i} END {print v}' "$log")"
  if [ -n "$usd" ]; then uv run budget.py add "$LANG_CODE" "$stage" "$usd"; fi
  rm -f "$log"
}

# 1. Human rows. The generated files in the config are optional, so this works before
#    anything has been generated and again afterwards.
uv run python -m botest_training.build "configs/lang/$LANG_CODE.yaml"

# 2. Generated mirrors and polished pairs from the models that can write the language.
#
#    The sources are the training AND validation human rows, not training alone. Mirrors
#    inherit their source document's `group`, and the split is a hash of that group, so
#    generating only from `train.jsonl` guaranteed that every generated row hashed back
#    to training and the validation split came out 100% human. `calibrate.py` fits the
#    thresholds on validation by choosing the operating point that catches the most
#    generated text within the false-positive budget - with no generated text to catch it
#    had nothing to spend the budget on, and settled on thresholds that flagged 0.0-1.4%
#    of human validation documents against a 5% bar. That cost 3-21 points of recall per
#    language on the frozen sets, and it was invisible because the calibration report
#    only prints the human side.
cat "$ROOT/data/train.jsonl" "$ROOT/data/val.jsonl" > "$ROOT/data/_gen_sources.jsonl"
run mirror uv run python -m botest_training.gen --mode mirror --backend hf --models "$TRAIN_MODELS" \
  --input "$ROOT/data/_gen_sources.jsonl" --lang "$LANG_CODE" --limit "$MIRRORS" --max-usd "$CAP_MIRROR" \
  --workers 32 --out "$ROOT/gen/mirror.jsonl"
run polish uv run python -m botest_training.gen --mode polish --backend hf --models "$TRAIN_MODELS" \
  --input "$ROOT/data/_gen_sources.jsonl" --lang "$LANG_CODE" --limit "$POLISH" --max-usd "$CAP_POLISH" \
  --workers 32 --out "$ROOT/gen/polish.jsonl"

[ -n "$DRY" ] && exit 0
uv run budget.py show >&2

# 3. Mixed provenance, both directions. Free: it rearranges what we already have.
uv run python -m botest_training.mixed --human "$ROOT/data/train.jsonl" \
  --generated "$ROOT/gen/mirror.jsonl" --lang "$LANG_CODE" --limit 6000 --out "$ROOT/mixed/spliced.jsonl"
uv run python -m botest_training.mixed --human "$ROOT/data/train.jsonl" \
  --generated "$ROOT/gen/mirror.jsonl" --lang "$LANG_CODE" --limit 4000 --reverse \
  --out "$ROOT/mixed/spliced_rev.jsonl"

# 4. Rebuild, now with the generated and spliced rows in it.
uv run python -m botest_training.build "configs/lang/$LANG_CODE.yaml"

# 5. That language's frozen held-out set: test-split documents, generator families that
#    produced none of the training data, and prompt wording that never appears in it.
uv run python -m botest_training.build "configs/lang/${LANG_CODE}_heldout.yaml"
# The held-out generation is the part I left out of the first estimate: at 1500 and
# 1000 it would have added about 2.30 USD per language and pushed the round over the
# ceiling. 900 and 400 give enough documents to measure a per-language gate to about
# a point and a half, for about 1.20.
run heldout_mirror uv run python -m botest_training.gen --mode mirror --backend hf --models "$HELDOUT_MODELS" \
  --prompt-set heldout --input "$ROOT/heldout/test.jsonl" --lang "$LANG_CODE" --limit 650 \
  --max-usd 1.6 --workers 32 --out "$ROOT/heldout_gen/mirror.jsonl"
run heldout_polish uv run python -m botest_training.gen --mode polish --backend hf --models "$HELDOUT_MODELS" \
  --prompt-set heldout --input "$ROOT/heldout/test.jsonl" --lang "$LANG_CODE" --limit 300 \
  --max-usd 1 --workers 32 --out "$ROOT/heldout_gen/polish.jsonl"
uv run python -m botest_training.build "configs/lang/${LANG_CODE}_heldout.yaml"

echo "== $LANG_CODE done: $ROOT/data and $ROOT/heldout" >&2
wc -l "$ROOT"/data/*.jsonl "$ROOT"/heldout/*.jsonl >&2
