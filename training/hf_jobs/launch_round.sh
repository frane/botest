#!/usr/bin/env bash
# Build one round's data locally, upload it with the current code, and start the
# training job on HF Jobs.   usage: hf_jobs/launch_round.sh r0 [flavor]
set -euo pipefail
cd "$(dirname "$0")/.."
ROUND="$1"; FLAVOR="${2:-a100-large}"; N="${ROUND#r}"
REPO="${BLOAT_CLEARING_WORK_REPO:-fbandov/bloat-clearing-work}"
uv run python -m bloat_clearing_training.build "configs/v1_round$N.yaml"
tmp="$(mktemp -d)"; rsync -a --exclude __pycache__ src configs pyproject.toml "$tmp/"
hf upload "$REPO" "$tmp" code --repo-type dataset
hf upload "$REPO" "runs/v1/data_round$N" "runs/v1/data_round$N" --repo-type dataset
hf jobs uv run hf_jobs/stage.py --flavor "$FLAVOR" --secrets HF_TOKEN --timeout 5h -d \
  -- --repo "$REPO" --stage train --round "$ROUND" --data "runs/v1/data_round$N"
