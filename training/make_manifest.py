#!/usr/bin/env python3
"""Turn a trained model directory into the manifest the binary ships with.

One file does two jobs, and that is deliberate. `botest model fetch` reads it to know
what to download and what each file's sha256 must be; `ModernBertTokens::load` reads the
same file, as `model.toml` inside the model directory, to know the format, the weights
file and which layers stay f32. Keeping them one file means the thing that was downloaded
and the thing that gets loaded cannot disagree about what the model is.

So `fetch` writes this manifest out as the directory's `model.toml` once every hash
matches, and never lists `model.toml` among the files to download: it is the manifest,
not a payload.

    uv run make_manifest.py --dir runs/v1/r12/model-fp16 \
        --name botest-v1-r12 --repo <owner>/<repo> --revision <commit sha> \
        --out ../crates/botest/models/default.toml

`--revision` must be a commit sha, not a branch: a branch moves, and a manifest that
pins a moving target pins nothing. Until the weights have a published home, leave
`--repo` and `--revision` out; the manifest is written with them empty and the binary
says the model has no published home rather than fetching something else. That is the
difference between a tool that is not finished and a tool that lies: a stranger who
runs `fetch` against an unpublished manifest is told to install a local directory, not
quietly given a different model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# Everything the scorer opens, in the order fetch should pull it: the small files first,
# so a run that dies on the half-gigabyte download has already proved the rest is right.
PAYLOAD = ["config.json", "head.json", "calibration.json", "tokenizer.json"]
# model.toml is this manifest and is written, not downloaded.
NEVER = {"model.toml"}
# What `load_candle` in crates/botest/src/lib.rs will accept. A manifest naming anything
# else describes a model this binary cannot load.
COMPUTES = {"f32", "q8_0"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dir", required=True, type=Path, help="the model directory to describe")
    ap.add_argument("--name", required=True, help="the model's name, also its directory in the cache")
    ap.add_argument("--repo", default="", help="owner/repo the files are published under")
    ap.add_argument("--revision", default="", help="the commit sha to pin (not a branch)")
    ap.add_argument("--weights", default="model.safetensors")
    ap.add_argument("--format", default="candle-modernbert-token")
    # `quant` is the precision the scorer *computes* in, which is a different thing from
    # the dtype the weights are *stored* as, and reading one off the other shipped a
    # manifest that said `quant = "fp16"` and made the loader refuse the model it had
    # just downloaded and verified. fp16 weights are read into f32 tensors; the storage
    # dtype is recorded beside it, for the reader, and is not a knob.
    ap.add_argument("--quant", default="f32", choices=sorted(COMPUTES), help="the precision the scorer runs in")
    ap.add_argument("--out", type=Path, help="write here instead of stdout")
    args = ap.parse_args()

    d: Path = args.dir
    if not d.is_dir():
        print(f"not a directory: {d}", file=sys.stderr)
        return 1

    if args.revision and len(args.revision) < 40:
        print(
            f"--revision {args.revision!r} is not a 40-character commit sha. A branch or "
            "tag moves, and a manifest that pins a moving target pins nothing.",
            file=sys.stderr,
        )
        return 1

    files = [f for f in PAYLOAD if (d / f).exists()] + [args.weights]
    missing = [f for f in files if not (d / f).exists()]
    if missing:
        print(f"missing from {d}: {', '.join(missing)}", file=sys.stderr)
        return 1
    if set(files) & NEVER:
        print("model.toml is the manifest; it is written, not downloaded", file=sys.stderr)
        return 1

    # The languages the manifest advertises are exactly the ones the calibration will
    # judge. Writing them by hand is how four languages came to be scored while the
    # documentation said they were refused.
    cal = json.loads((d / "calibration.json").read_text())
    langs = sorted(k for k, v in cal.get("languages", {}).items() if v.get("calibrated"))
    if not langs:
        print(f"{d}/calibration.json marks no language calibrated", file=sys.stderr)
        return 1

    # safetensors' header is a JSON object whose length is the first 8 bytes.
    with (d / args.weights).open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    dtypes = {v["dtype"] for k, v in header.items() if k != "__metadata__"}
    storage = {"F32": "f32", "F16": "fp16", "BF16": "bf16"}.get(
        next(iter(dtypes)) if len(dtypes) == 1 else "", "mixed"
    )

    total = sum((d / f).stat().st_size for f in files)
    lines = [
        f"# {args.name}. Generated by training/make_manifest.py from {d}; do not hand-edit.",
        "#",
        "# This file is both halves of the model's identity: the list `botest model fetch`",
        "# downloads and verifies, and the descriptor the scorer loads as the directory's",
        "# model.toml. They cannot drift apart because they are the same bytes.",
        "",
        f'name = "{args.name}"',
        f'repo = "{args.repo}"',
        f'revision = "{args.revision}"',
        f'format = "{args.format}"',
        f'quant = "{args.quant}"',
        f'storage = "{storage}"',
        f"languages = {json.dumps(langs)}",
        f'weights = "{args.weights}"',
        "trained = true",
        f'calibration_version = "{cal.get("version", "")}"',
        "# `quant` is what the scorer computes in; `storage` is the dtype on disk, which",
        "# the loader upcasts. They are different questions and were once the same line.",
        "# Weight names kept f32 when the rest runs quantised. Measured per model by",
        "# parity/choose_f32_layers.sh; empty means the whole network runs at `quant`.",
        "f32_layers = []",
        "",
        f"# {len(files)} files, {total / 1e6:.0f} MB.",
    ]
    for f in files:
        lines += ["", "[[files]]", f'path = "{f}"', f'sha256 = "{sha256(d / f)}"']
    body = "\n".join(lines) + "\n"

    if args.out:
        args.out.write_text(body)
        print(f"wrote {args.out}: {len(files)} files, {total / 1e6:.0f} MB, {len(langs)} languages", file=sys.stderr)
        if not args.repo or not args.revision:
            print(
                "repo and revision are empty: `botest model fetch` will refuse and point at "
                "`botest model install <dir>` until the weights are published.",
                file=sys.stderr,
            )
    else:
        print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
