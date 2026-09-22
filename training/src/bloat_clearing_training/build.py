"""Collect the sources named in a config into train/val/test JSONL files.

    uv run python -m bloat_clearing_training.build configs/smoke.yaml

Writes <out>/{train,val,test}.jsonl and <out>/DATA.md with counts per source,
label, language and split, plus each source's licence and dating note.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import yaml

from .sources import SOURCES, jsonl, split_of


def main() -> None:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    files = {s: open(out / f"{s}.jsonl", "w") for s in ("train", "val", "test")}
    counts: collections.Counter = collections.Counter()
    seen: set[str] = set()
    notes = []
    for entry in cfg["sources"]:
        name, limit = entry["name"], int(entry["limit"])
        if name.endswith(".jsonl") and entry.get("optional") and not Path(name).exists():
            print(f"{name}: optional and absent, skipped", file=sys.stderr)
            notes.append((name, "-", "absent in this build"))
            continue
        if name.endswith(".jsonl"):
            load, lic, dating = jsonl(name), entry.get("licence", "see file"), entry.get("dating", "see file")
        else:
            src = SOURCES[name]
            load, lic, dating = src.load, src.licence, src.human_dating
        notes.append((name, lic, dating))
        got = 0
        for r in load(limit, seed):
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            split = entry.get("split") or split_of(r["group"])
            files[split].write(json.dumps(r, ensure_ascii=False) + "\n")
            counts[(split, r["lang"], r["label"], r["source"].split("/")[0])] += 1
            got += 1
        print(f"{name}: {got}", file=sys.stderr)
    for f in files.values():
        f.close()

    lines = ["# Training data", "", f"Config: `{sys.argv[1]}`, seed {seed}.", "", "| split | lang | label | source | rows |", "|---|---|---|---|---|"]
    for (split, lang, label, source), n in sorted(counts.items()):
        lines.append(f"| {split} | {lang} | {label} | {source} | {n} |")
    lines += ["", "| source | licence | how the human side is dated |", "|---|---|---|"]
    lines += [f"| {n} | {l} | {d} |" for n, l, d in notes]
    (out / "DATA.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    import os

    main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Streaming dataset readers leave non-daemon threads that block interpreter exit.
    os._exit(0)
