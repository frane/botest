#!/usr/bin/env python3
"""Halve the download by storing the weights at float16.

563 MB is the adoption cost of a tool whose point is running locally, and 73% of it
is an embedding table for a 256,000-token multilingual vocabulary serving nine
Latin-script languages. The obvious attack is to drop the unused rows - only ~66,000
tokens ever appear in the corpus - and it does not work: BPE merges are ordered and
the vocabulary is their closure, so keeping every merge leaves rules pointing at
tokens that no longer exist and the tokeniser refuses to load, while filtering them
changes how the same string segments. Four attempts, two of them scoring plausibly
until the numbers were compared against the full model, one inverting half the
held-out set from 0.003 to 0.994.

float16 gets the same 50% with no structural change: same vocabulary, same tokeniser,
same ids, half the bytes per weight. Measured against the f32 model on 40 held-out
documents: 38 identical, the other two apart by 0.001, which is the last digit the
score is reported at. Candle reads the dtype from the file, so nothing else changes.

    uv run training/to_fp16.py --model runs/v1/r12/model --out runs/v1/r12/model-fp16

Then compare, always, before shipping it:

    ./target/release/botest-eval --model-dir <f32>  --data X --dump a.csv
    ./target/release/botest-eval --model-dir <fp16> --data X --dump b.csv
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src, out = Path(args.model), Path(args.out)
    weights = load_file(src / "model.safetensors")
    before = sum(v.numel() * v.element_size() for v in weights.values())
    # Integer tensors stay as they are: casting a token-type or position buffer to a
    # float would be a silent type change, not a saving.
    weights = {k: (v.half() if v.is_floating_point() else v) for k, v in weights.items()}
    after = sum(v.numel() * v.element_size() for v in weights.values())

    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy2(f, out / f.name)
    save_file(weights, out / "model.safetensors")

    print(f"{before / 1e6:.0f} MB -> {after / 1e6:.0f} MB  ({1 - after / before:.0%} smaller)")
    print(f"wrote {out}")
    print("\nCompare it against the f32 model before shipping: half the file is a reason "
          "to check, not a reason to trust.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
