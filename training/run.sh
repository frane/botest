#!/usr/bin/env bash
# Reproducible pipeline, from data to a model directory the Rust binary loads.
#
#   ./run.sh smoke        laptop, minutes, checks the pipeline (no spending)
#   ./run.sh v1           the real run on a rented GPU (see BUDGET.md first)
#
# Environment:
#   BASE                  base encoder (default jhu-clsp/mmBERT-small; base only if small measurably fails)
#   BLOAT_CLEARING_S3     optional s3://bucket/prefix; artefacts are synced there after each stage
#   S3_ENDPOINT           optional endpoint for S3-compatible storage (R2, B2, MinIO)
#   OPENROUTER_API_KEY    needed only for the gen stages of v1
set -euo pipefail
cd "$(dirname "$0")"
PLAN="${1:?usage: run.sh smoke|v1}"
BASE="${BASE:-jhu-clsp/mmBERT-small}"
RUN="runs/$PLAN"
REPO="$(cd .. && pwd)"
py() { uv run python -m "bloat_clearing_training.$@"; }

sync_s3() {
  [ -n "${BLOAT_CLEARING_S3:-}" ] || return 0
  aws s3 sync "$RUN" "$BLOAT_CLEARING_S3/$PLAN" ${S3_ENDPOINT:+--endpoint-url "$S3_ENDPOINT"} --exclude "*/data/*.jsonl"
}

train_round() {  # $1 = round name, $2 = data dir, rest = extra train args
  local r="$1" data="$2"; shift 2
  py train --data "$data" --out "$RUN/$r/ckpt" --base "$BASE" "$@"
  py calibrate --ckpt "$RUN/$r/ckpt" --data "$data" --out "$RUN/$r/calibration.json" --version "$PLAN-$r"
  py export --base "$BASE" --from-checkpoint "$RUN/$r/ckpt" --out "$RUN/$r/model" --name "mmbert-bloat-$PLAN-$r"
  cp "$RUN/$r/calibration.json" "$RUN/$r/model/calibration.json"
  (cd "$REPO" && cargo build --release -q -p bloat-clearing-eval && ./target/release/bloat-clearing-eval \
      --model-dir "training/$RUN/$r/model" --calibration "training/$RUN/$r/calibration.json" \
      --data "training/$data/test.jsonl" --gates) > "$RUN/$r/METRICS.md"
  # Out of distribution: the repository fixtures (2026 generators, public-domain human text).
  (cd "$REPO" && ./target/release/bloat-clearing-eval --model-dir "training/$RUN/$r/model" \
      --calibration "training/$RUN/$r/calibration.json" --gates) > "$RUN/$r/METRICS_fixtures.md"
  cat "$RUN/$r/METRICS.md"
  sync_s3
}

case "$PLAN" in
  smoke)
    [ -n "${SKIP_BUILD:-}" ] || py build configs/smoke.yaml
    train_round r0 "$RUN/data" --max-steps 300 --batch 8 --max-len 256 --lr 5e-5
    ;;
  v1)
    # Generated 2026 text is the primary training signal (training/SMOKE.md); the public
    # sets are secondary. Nothing trains until the generated sets exist.
    py build configs/v1.yaml
    MODELS_FRONTIER="$(tr -d ' \n' < configs/frontier_models.txt)"
    # v1 is English only for the calibrated model path (spec correction 2026-09-23).
    # A further language is a data contribution: the same stages with --lang set.
    MODELS_HF="$(tr -d ' \n' < configs/hf_models.txt)"
    for lang in en; do
      # 2026 open-weights generators via the Hugging Face router (billed to the HF account).
      py gen --mode mirror --backend hf --models "$MODELS_HF" --input "$RUN/data/train.jsonl" \
        --lang "$lang" --limit 15000 --max-usd 12 --workers 24 --out "$RUN/gen/open_$lang.jsonl" ${DRY:+--dry-run}
      py gen --mode polish --backend hf --models "$MODELS_HF" --input "$RUN/data/train.jsonl" \
        --lang "$lang" --limit 8000 --max-usd 7 --workers 24 --out "$RUN/gen/open_polished_$lang.jsonl" ${DRY:+--dry-run}
      py gen --mode mirror --backend cli --models "$(tr -d ' \n' < configs/cli_models.txt)" --input "$RUN/data/train.jsonl" \
        --lang "$lang" --limit 900 --workers 6 --out "$RUN/gen/frontier_$lang.jsonl" ${DRY:+--dry-run}
      py gen --mode polish --backend cli --models "$(tr -d ' \n' < configs/cli_models.txt)" --input "$RUN/data/train.jsonl" \
        --lang "$lang" --limit 600 --workers 6 --out "$RUN/gen/polished_$lang.jsonl" ${DRY:+--dry-run}
      true || py gen --mode mirror --backend openrouter --models "$MODELS_FRONTIER" --input "$RUN/data/train.jsonl" \
        --lang "$lang" --limit 1500 --max-usd 12 --out "$RUN/gen/frontier_$lang.jsonl" ${DRY:+--dry-run}
      py gen --mode polish --backend openrouter --models "$MODELS_FRONTIER" --input "$RUN/data/train.jsonl" \
        --lang "$lang" --limit 1000 --max-usd 8 --out "$RUN/gen/polished_$lang.jsonl" ${DRY:+--dry-run}
    done
    if [ -n "${DRY:-}" ]; then echo "dry run: estimates above, nothing spent"; exit 0; fi
    for f in open_en open_polished_en; do
      [ -s "$RUN/gen/$f.jsonl" ] || { echo "missing generated set $RUN/gen/$f.jsonl; refusing to train on public sets alone"; exit 3; }
    done
    py build configs/v1_round0.yaml
    train_round r0 "$RUN/data_round0" --epochs 2 --batch 32 --max-len 512
    for round in 1 2; do
      for src in wiki_en federal_register eurlex_en gutenberg_en; do
        py mine --ckpt "$RUN/r$((round-1))/ckpt" --calibration "$RUN/r$((round-1))/calibration.json" \
          --source "$src" --limit 20000 --seed "$round" --out "$RUN/mine/round${round}_$src.jsonl"
      done
      cat "$RUN"/mine/round${round}_*.jsonl > "$RUN/mine/round$round.jsonl"
      for lang in en; do
        py gen --mode mirror --backend hf --models "$MODELS_HF" --input "$RUN/mine/round$round.jsonl" \
          --lang "$lang" --limit 3000 --max-usd 4 --workers 24 --out "$RUN/gen/mirror_round${round}_$lang.jsonl"
      done
      py build "configs/v1_round$round.yaml"
      train_round "r$round" "$RUN/data_round$round" --epochs 2 --batch 32 --max-len 512
    done
    # Base only if small measurably fails on the 2026-generator fixtures (sentence AUROC below 0.85):
    #   BASE=jhu-clsp/mmBERT-base ./run.sh v1
    ;;
  *) echo "unknown plan $PLAN"; exit 2 ;;
esac
