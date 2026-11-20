# /// script
# requires-python = ">=3.11"
# ///
"""Freeze an attacked copy of a held-out set: same documents, surface attacks with a
fixed seed. Written once and then treated as frozen, like the held-out set itself.

    uv run training/make_attacked_heldout.py                  # English, the shared set
    uv run training/make_attacked_heldout.py --langs es,fr,pt # each language's own set
    uv run training/make_attacked_heldout.py --langs all

A language ships with a robustness claim or it ships without one. Round 8 added four
languages and there was no attacked set for any of them, so there was nothing to claim
either way.

What these sets do and do not cover, per attack type:

- typos, whitespace, invisible characters: character-level, and apply to any script.
- homoglyphs: the map substitutes Cyrillic look-alikes for Latin letters, so it changes
  Latin-script text and leaves text that is already Cyrillic, or Japanese, almost alone.
- synonym swap: the word list is English. It does not fire on Spanish, French,
  Portuguese, Russian or Japanese at all.

So a non-English attacked number covers three of five attack types in full and one
partly. That is written into the output rows (`attacks`) and counted in the summary, so
a table built from these files can say which attacks actually landed rather than
implying all five.
"""

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from botest_training.attacks import apply, sample_attacks  # noqa: E402

HERE = Path(__file__).parent
# English lives on the shared frozen set; every other language has its own.
SHARED = HERE / "runs/v1/heldout/test.jsonl"
SEED = 606


def target(lang: str) -> tuple[Path, Path]:
    if lang == "en":
        return SHARED, SHARED.with_name("test_attacked.jsonl")
    d = HERE / "runs/v1/lang" / lang / "heldout"
    return d / "test.jsonl", d / "test_attacked.jsonl"


def build(lang: str, seed: int, force: bool = False) -> bool:
    src, out = target(lang)
    if not src.exists():
        print(f"{lang}: no held-out set at {src}", file=sys.stderr)
        return False
    # Frozen means frozen. Published numbers are measured against these exact bytes, and
    # rewriting the file changes what an old number meant without changing the number.
    # This script overwrote the English set once, by deriving a per-language seed for it.
    if out.exists() and not force:
        print(f"{lang}: {out.name} already exists and is frozen; --force to rewrite it", file=sys.stderr)
        return False
    # English keeps the bare seed, because its attacked set is frozen and published
    # numbers are measured against those exact bytes: deriving a per-language seed for it
    # rewrote the file with a different set, which is a silent break of a frozen set.
    # Every other language gets a seed of its own so no two share a sequence of attacks.
    rng = random.Random(seed if lang == "en" else seed + sum(ord(c) for c in lang))
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    written, counts, landed = [], collections.Counter(), collections.Counter()
    for r in rows:
        names = sample_attacks(rng, p=1.0, max_n=2)  # every document is attacked in this set
        text, applied = apply(r["text"], rng, names)
        counts[",".join(applied)] += 1
        for a in applied:
            landed[a] += 1
        # An attack that was chosen but changed nothing is worth seeing: it is the
        # difference between "survived the attack" and "was never attacked".
        if text == r["text"]:
            counts["(no change)"] += 1
        written.append({**r, "text": text, "attacks": applied, "attack_seed": seed})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in written))
    print(f"{lang}: wrote {len(written)} attacked documents to {out}")
    for k, v in landed.most_common():
        print(f"    {k}: {v}")
    if counts["(no change)"]:
        print(f"    documents the attack left byte-identical: {counts['(no change)']}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="en", help="comma-separated, or 'all' for every built language")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--force", action="store_true", help="rewrite a set that already exists (it is frozen)")
    args = ap.parse_args()

    if args.langs == "all":
        langs = ["en"] + sorted(p.name for p in (HERE / "runs/v1/lang").iterdir() if (p / "heldout").is_dir())
    else:
        langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    ok = sum(build(l, args.seed, args.force) for l in langs)
    print(f"{ok} of {len(langs)} languages")


if __name__ == "__main__":
    main()
