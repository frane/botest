#!/usr/bin/env sh
# Rebuilds eval/RESULTS.md from the fixtures. Needs the placeholder model
# (botest model fetch); without it the model columns read n/a.
set -eu
cd "$(dirname "$0")/.."
cargo build --release -q -p botest-eval
./target/release/botest-eval --write-pairs "$@" > eval/RESULTS.md
cat eval/RESULTS.md
