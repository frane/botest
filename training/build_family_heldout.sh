#!/usr/bin/env bash
# Per-model-family held-out sets, for every shipping language.
#
# The frontier held-out sets built before this one were Claude-only, and the recall
# figure they produced (93.4% pooled) got reported as "frontier recall". It is not: of
# 78,621 generated documents the project holds, 24,374 are Claude, 936 GPT, 48 Gemini
# and 0 Grok, so Claude is both the best-represented family in training and the only one
# ever measured. Spanish, French, Italian and Turkish each scored 100% on Claude text,
# which makes them the least trustworthy numbers we have rather than the best ones.
#
# One job per human source, one run per family, so each family rewrites the SAME frozen
# sources: a paired comparison instead of two independent samples. The sources are the
# first 100 picks of the same seed-7, 30-per-domain draw the Claude sets used, so those
# rows line up too.
#
# Limits, deliberately: two workers, one pass, no retry across rate-limit windows. These
# are agent CLIs on a subscription, not metered endpoints - one short paragraph from
# codex measured 10,055 tokens of harness overhead - so the cost is someone's plan, and
# the circuit breaker in gen.py drops a model after five unusable answers rather than
# grinding against a wall.
set -u
cd "$(dirname "$0")/.."
SRC=runs/v1/frontier_fam/sources   # relative to training/, built by prepare_family_sources.py
OUT=training/runs/v1/frontier_fam/heldout
mkdir -p "$OUT"
LANGS="en de es fr it nl pl pt tr"
# family:cli:model
FAMILIES="${FAMILIES:-gpt:codex:gpt-5.6-terra gemini:agy:gemini-3.8-flash-high grok:grok:grok-4.6}"

for fam_spec in $FAMILIES; do
  fam="${fam_spec%%:*}"; spec="${fam_spec#*:}"
  for lang in $LANGS; do
    src="training/$SRC/$lang.jsonl"
    out="$OUT/${fam}_${lang}_heldout.jsonl"
    [ -s "$src" ] || { echo "== $fam $lang: no sources, skipped"; continue; }
    want=$(wc -l < "$src")
    # A metered backend needs a per-language count, not the whole source file: Mistral
    # bills about $0.056 a usable document through the agent CLI, so nine languages of
    # 100 is $50 and nine of 40 is $20.
    [ -n "${BOTEST_FAM_LIMIT:-}" ] && [ "$want" -gt "$BOTEST_FAM_LIMIT" ] && want=$BOTEST_FAM_LIMIT
    have=$( [ -f "$out" ] && wc -l < "$out" || echo 0 )
    if [ "$have" -ge "$want" ]; then echo "== $fam $lang: already $have"; continue; fi
    echo "== $fam $lang: $want sources, $have done, start $(date +%H:%M)"
    # Keep the whole stderr. The first run of this script piped it through `tail -2`,
    # so when the GPT plan ran out after 289 documents the reason was discarded and all
    # that survived was "0 kept, 100 failed" - a wall with no message on it.
    log="$OUT/${fam}_${lang}.log"
    (cd training && uv run python -m botest_training.gen \
        --mode mirror --backend cli --models "$spec" \
        --input "$SRC/$lang.jsonl" --lang "$lang" --limit "$want" \
        --prompt-set heldout --workers 2 --cli-timeout 240 \
        --out "../$out" > "../$log" 2>&1)
    got=$( [ -f "$out" ] && wc -l < "$out" || echo 0 )
    echo "== $fam $lang: $got docs $(date +%H:%M)"
    tail -2 "$log"
    # A plan that has run out rejects in seconds, so the old script spent eight more
    # passes discovering the same wall eight more times. One empty language ends the
    # family; the next run resumes from the files already on disk.
    if [ "$got" -eq 0 ]; then
      echo "== $fam: nothing kept for $lang, stopping this family (resume later)"
      break
    fi
  done
done
echo "== family held-out done $(date +%H:%M)"
