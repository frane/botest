#!/usr/bin/env bash
# One language of Claude held-out text per run, so the set is built over days rather than
# out of one week's subscription.
#
# The Claude CLI draws on Frane's personal subscription, and a run that treats it as an
# unmetered backend empties it: a loop of forty passes with full parallelism and
# sleep-and-retry across rate-limit windows took a whole week's allowance in a day. The
# other families are plans this project can spend freely or cents on the API; this one
# is the machine's owner's own account, and it gets one language a day.
#
# Each language is ~90 documents and stops there. Run it from cron or by hand; it picks
# the first language that has no file yet, does that one, and exits.
#
#   training/claude_heldout_daily.sh            # the next language that is missing
#   training/claude_heldout_daily.sh de         # a named one
set -u
cd "$(dirname "$0")/.."
OUT=training/runs/v1/frontier_fam/heldout
SRC=training/runs/v1/frontier_fam/sources
LANGS="en de es fr it nl pl pt tr"

pick() {
  for l in $LANGS; do
    local have=0
    [ -f "$OUT/claude_${l}_heldout.jsonl" ] && have=$(wc -l < "$OUT/claude_${l}_heldout.jsonl")
    local want=0
    [ -f "$SRC/$l.jsonl" ] && want=$(wc -l < "$SRC/$l.jsonl")
    if [ "$want" -gt 0 ] && [ "$have" -lt "$want" ]; then echo "$l"; return; fi
  done
}

LANG_CODE="${1:-$(pick)}"
if [ -z "$LANG_CODE" ]; then
  echo "every language already has its Claude held-out set; nothing to do"
  exit 0
fi

src="$SRC/$LANG_CODE.jsonl"
out="$OUT/claude_${LANG_CODE}_heldout.jsonl"
want=$(wc -l < "$src")
have=$( [ -f "$out" ] && wc -l < "$out" || echo 0 )
echo "== claude $LANG_CODE: $want sources, $have already, $(date '+%Y-%m-%d %H:%M')"

# Two workers and one pass. No retry across a rate-limit window: if the allowance is
# gone, the run ends and tomorrow's picks up the same language where this left off,
# because gen.py skips the ids already in the output file.
(cd training && uv run python -m botest_training.gen \
   --mode mirror --backend cli --models "claude:sonnet" \
   --input "runs/v1/frontier_fam/sources/$LANG_CODE.jsonl" --lang "$LANG_CODE" \
   --limit "$want" --prompt-set heldout --workers 2 --cli-timeout 240 \
   --out "../$out" 2>&1 | tail -2)

echo "== claude $LANG_CODE: $( [ -f "$out" ] && wc -l < "$out" || echo 0 ) docs $(date '+%H:%M')"
