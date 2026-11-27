# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=0.30"]
# ///
"""Fetch the held-out fixtures that are not in the repository, and check every byte.

`fixtures/levels`, `levels_mixed`, `mirror_passages`, `splice_ontopic` and the non-English
`splice` files hold third-party text whose licences this repository has not cleared, so
they live in the private work repo instead. `heldout.lock` pins the revision and the
sha256 of each file; the round 16 and 17 numbers in `eval/PREREGISTERED_R1*.md` were
measured on exactly these bytes. Access needs a Hugging Face token with read rights on
that repo (`HF_TOKEN`, or `hf auth login`).

    uv run fixtures/fetch.py            # fetch what is missing, verify everything
    uv run fixtures/fetch.py --check    # verify the files on disk, download nothing

A file on disk that does not match its hash is reported and left alone: overwriting it
could destroy someone's rebuilt fixture, and fetching around it would measure against
something else without saying so.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "fixtures" / "heldout.lock"


def read_lock() -> tuple[str, str, list[tuple[str, str]]]:
    repo = rev = ""
    files: list[tuple[str, str]] = []
    for line in LOCK.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, _, rest = line.partition(" ")
        if key == "repo":
            repo = rest.strip()
        elif key == "revision":
            rev = rest.strip()
        else:
            files.append((key, rest.strip()))
    if not repo or not rev or not files:
        raise SystemExit(f"{LOCK}: needs a repo, a revision and at least one file")
    return repo, rev, files


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify the files on disk and download nothing")
    ap.add_argument("--root", type=Path, default=ROOT, help="where the fixtures/ tree goes (default: this checkout)")
    args = ap.parse_args()
    repo, rev, files = read_lock()
    missing, bad, ok = [], [], 0
    for digest, rel in files:
        p = args.root / rel
        if not p.exists():
            missing.append((digest, rel))
        elif sha256(p) != digest:
            bad.append(rel)
        else:
            ok += 1
    if missing and not args.check:
        from huggingface_hub import hf_hub_download

        for digest, rel in missing:
            got = Path(hf_hub_download(repo, rel, repo_type="dataset", revision=rev))
            if sha256(got) != digest:
                bad.append(rel)
                continue
            dest = args.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(got, dest)
            ok += 1
        missing = []
    print(f"{ok} of {len(files)} fixtures verified at {repo}@{rev[:12]}")
    for rel in bad:
        print(f"  hash mismatch: {rel}", file=sys.stderr)
    for _, rel in missing:
        print(f"  missing: {rel}", file=sys.stderr)
    return 1 if bad or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
