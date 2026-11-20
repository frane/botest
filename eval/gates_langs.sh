#!/usr/bin/env bash
# Every gate for every language a model claims to cover, each on its own frozen
# held-out set.
#
#   eval/gates_langs.sh training/runs/v1/r8/model eval/runs/r8
#
# The languages come from the model's own `languages` list, so a language the model was
# not trained on cannot quietly get a number from the rule layer alone; botest-eval
# refuses those anyway, and this keeps the refusal from stopping the run.
#
# One run at a time, enforced with a lock directory. Two instances sharing an output
# path is not a theoretical problem: it happened, both processes appended to the same
# CSV and the interleaved rows read exactly like a truncated dump.
set -u
cd "$(dirname "$0")/.."

MODEL="${1:?usage: eval/gates_langs.sh <model dir> [out dir]}"
OUT="${2:-eval/runs/$(basename "$(dirname "$MODEL")")}"
LOCK="$OUT/.lock"

mkdir -p "$OUT"
if ! mkdir "$LOCK" 2>/dev/null; then
  held=$(cat "$LOCK/pid" 2>/dev/null || echo "")
  if [ -n "$held" ] && kill -0 "$held" 2>/dev/null; then
    echo "pid $held is already running this; wait for it or stop it, and do not delete $OUT" >&2
    echo "(deleting the output directory takes the lock with it, which is how two runs" >&2
    echo " ended up writing to the same dumps)" >&2
    exit 1
  fi
  echo "taking over a stale lock from pid ${held:-unknown}" >&2
  rm -rf "$LOCK"
  mkdir "$LOCK"
fi
echo $$ > "$LOCK/pid"

# A trap that only cleans up does not stop the script: bash runs the handler and carries
# on with the next language, so a TERM aimed at this driver kills the current eval and
# the loop starts another one. The signal handlers exit, and they take the child with
# them, which is the whole difference between stopping a run and confusing it.
child=""
pids=""
running=0
JOBS="${BOTEST_GATE_JOBS:-1}"
cleanup() { rm -rf "$LOCK"; }
stop() {
  for p in $pids; do kill "$p" 2>/dev/null; done
  [ -n "$child" ] && kill "$child" 2>/dev/null
  cleanup
  echo "stopped" >&2
  exit 130
}
trap cleanup EXIT
trap stop INT TERM

BIN=./target/release/botest-eval
[ -x "$BIN" ] || { echo "build it first: cargo build --release -p botest-eval --features candle" >&2; exit 1; }

LANGS=$(sed -n 's/^languages *= *//p' "$MODEL/model.toml" | tr -d '[]" ' | tr ',' ' ')
[ -n "$LANGS" ] || { echo "no languages in $MODEL/model.toml" >&2; exit 1; }
echo "model: $MODEL" >&2
echo "languages: $LANGS" >&2

for lang in $LANGS; do
  # English is measured on the shared frozen set so it stays comparable with round 7.
  if [ "$lang" = en ]; then
    d=training/runs/v1/heldout/test.jsonl
  else
    d=training/runs/v1/lang/$lang/heldout/test.jsonl
  fi
  if [ ! -f "$d" ]; then
    echo "== $lang: no held-out set at $d"
    continue
  fi
  # Clear this language's previous output here, inside the lock, so that nobody has a
  # reason to delete the directory from outside it.
  rm -f "$OUT/$lang.csv" "$OUT/$lang.md" "$OUT/$lang.err"
  start=$(date +%s)
  # In the background and waited for, so that a TERM to this driver can reach the eval
  # rather than leaving it running against a dump nobody owns any more.
  #
  # BOTEST_GATE_JOBS runs several languages at once. Leave it at 1 unless the machine has
  # memory to spare: measured here, three concurrent runs managed 93 documents a minute
  # between them where one run alone managed 275. Each holds its own copy of a 569 MB
  # model and the scorer already uses every core, so the copies compete for both and the
  # machine starts swapping. Parallelism makes this slower, not faster.
  "$BIN" --model-dir "$MODEL" --calibration "$MODEL/calibration.json" \
    --data "$d" --gates --dump "$OUT/$lang.csv" > "$OUT/$lang.md" 2>"$OUT/$lang.err" &
  pids="$pids $!"
  running=$(( running + 1 ))
  if [ "$running" -ge "$JOBS" ]; then
    wait -n 2>/dev/null || wait
    running=$(( running - 1 ))
  fi
done

wait
echo "== all done; gate tables:"
for lang in $LANGS; do
  [ -f "$OUT/$lang.md" ] && sed -n '/^## Gates/,/^False positives/p' "$OUT/$lang.md" | grep "^| $lang "
done
