#!/usr/bin/env bash
# Build one round's data locally, upload it with the current code, and start the
# training job on HF Jobs.
#   usage: hf_jobs/launch_round.sh <round> [flavor] [config]
#   round r0..r2 use configs/v1_round<N>.yaml; any other round needs the config named.
set -euo pipefail
cd "$(dirname "$0")/.."
ROUND="$1"; FLAVOR="${2:-a100-large}"; N="${ROUND#r}"
CONFIG="${3:-configs/v1_round$N.yaml}"
DATA="$(python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['out'])" "$CONFIG")"
REPO="${BLOAT_CLEARING_WORK_REPO:-fbandov/bloat-clearing-work}"
uv run python -m bloat_clearing_training.build "$CONFIG"
tmp="$(mktemp -d)"; rsync -a --exclude __pycache__ src configs pyproject.toml "$tmp/"
hf upload "$REPO" "$tmp" code --repo-type dataset
hf upload "$REPO" "$DATA" "$DATA" --repo-type dataset
hf jobs uv run hf_jobs/stage.py --flavor "$FLAVOR" --secrets HF_TOKEN --timeout 5h -d \
  -- --repo "$REPO" --stage train --round "$ROUND" --data "$DATA"
