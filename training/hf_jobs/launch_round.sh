#!/usr/bin/env bash
# Build one round's data locally, upload it with the current code, and start the
# training job on HF Jobs.
#   usage: hf_jobs/launch_round.sh <round> [flavor] [config]
#   round r0..r2 use configs/v1_round<N>.yaml; any other round needs the config named.
set -euo pipefail
cd "$(dirname "$0")/.."
ROUND="$1"; FLAVOR="${2:-a100-large}"; N="${ROUND#r}"
CONFIG="${3:-configs/v1_round$N.yaml}"
# Round 6 changes the loss, not the data: BOTEST_DATA points at an existing data
# directory in the work repo and skips the local build. BOTEST_TRAIN_ARGS passes the
# round's training flags through to stage.py.
DATA_OVERRIDE="${BOTEST_DATA:-}"
TRAIN_ARGS="${BOTEST_TRAIN_ARGS:-}"
if [ -n "$DATA_OVERRIDE" ]; then DATA="$DATA_OVERRIDE"; else
  DATA="$(python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['out'])" "$CONFIG")"
fi
# The private work repo keeps its old name on purpose: the new name is not to appear
# anywhere outside this machine, including in an HF repo id, until Frane releases.
REPO="${BOTEST_WORK_REPO:-fbandov/bloat-clearing-work}"
if [ -z "$DATA_OVERRIDE" ]; then
  uv run python -m botest_training.build "$CONFIG"
fi
tmp="$(mktemp -d)"; rsync -a --exclude __pycache__ src configs pyproject.toml "$tmp/"
hf upload "$REPO" "$tmp" code --repo-type dataset
# An override usually points at data already in the repo; BOTEST_UPLOAD_DATA=1 says it
# does not. Getting this wrong costs a job that downloads the code, finds no data and
# dies, which is how the first multilingual round ended.
if [ -z "$DATA_OVERRIDE" ] || [ -n "${BOTEST_UPLOAD_DATA:-}" ]; then
  hf upload "$REPO" "$DATA" "$DATA" --repo-type dataset
fi
set -- --repo "$REPO" --stage train --round "$ROUND" --data "$DATA"
if [ -n "$TRAIN_ARGS" ]; then set -- "$@" --train-args "$TRAIN_ARGS"; fi
# Round 14 changes the encoder; stage.py's own default is mmBERT-small.
if [ -n "${BOTEST_BASE:-}" ]; then set -- "$@" --base "$BOTEST_BASE"; fi
# The timeout has to cover the longest round, not the last one. Training time scales with
# the balanced corpus, not the raw one: train.py pads every (lang, label) cell up to the
# largest, so seven languages cost round 8 about 26k optimiser steps and thirteen cost
# round 9 about 219k. At the ~8 steps a second an a100-large sustains that is over seven
# hours, and a 5h timeout killed round 9 at step 144,660 with nothing saved, because the
# checkpoint is written only after the loop finishes. Override with BOTEST_JOB_TIMEOUT.
hf jobs uv run hf_jobs/stage.py --flavor "$FLAVOR" --secrets HF_TOKEN \
  --timeout "${BOTEST_JOB_TIMEOUT:-10h}" -d -- "$@"
