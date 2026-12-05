#!/usr/bin/env bash
# Put the model inside the packaged app so it works on first open, with no download.
# Usage: app/bundle_model.sh <packaged app: dist/botest.app or a linux/windows dir> <model dir>
# The model dir is what `botest model fetch` produces (model.toml plus the pinned files).
set -euo pipefail
app="$1"; model="$2"
if [ -d "$app/Contents" ]; then dest="$app/Contents/Resources/model"; else dest="$app/model"; fi
rm -rf "$dest"; mkdir -p "$dest"
for f in model.toml config.json head.json calibration.json tokenizer.json model.safetensors; do
  cp "$model/$f" "$dest/"
done
# Adding files invalidates the ad hoc signature nsh gave the macOS bundle; sign it again.
if [ -d "$app/Contents" ]; then codesign --force --deep -s - "$app"; fi
echo "bundled $(du -sh "$dest" | cut -f1) model into $app"
