#!/usr/bin/env python3
"""Generate the real-use texts from prompts.jsonl, one Claude and one Codex text per prompt.

Resumable: ids already in the output are skipped. Runs each CLI from an empty directory
so no project instructions leak into the text (see training gen.py). Short answers are
kept: short is the point of this set.

    uv run --project training python eval/realuse/generate.py \
        --prompts eval/realuse/prompts.jsonl --out fixtures/realuse/gen.jsonl
"""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training/src"))
from botest_training.gen import CODEX_NOISE, PREAMBLE, THINK  # noqa: E402

CLIS = {
    "claude:sonnet": lambda p, f: ["claude", "-p", "--model", "sonnet", p],
    "claude:opus": lambda p, f: ["claude", "-p", "--model", "claude-opus-5-5", p],
    "claude:fable": lambda p, f: ["claude", "-p", "--model", "claude-fable-5-1", p],
    # codex prints its answer twice around hook and token lines; --output-last-message
    # writes just the answer, which is what is read back.
    "codex:gpt-5.6-terra": lambda p, f: ["codex", "exec", "--skip-git-repo-check", "-m", "gpt-5.6-terra",
                                         "--output-last-message", f, p],
}


def clean(spec: str, text: str) -> str:
    if spec.startswith("codex"):
        text = "\n".join(l for l in text.splitlines() if not CODEX_NOISE.match(l.strip()))
    lines = THINK.sub("", text).strip().splitlines()
    while lines and (PREAMBLE.match(lines[0].strip()) or not lines[0].strip()):
        lines.pop(0)
    return "\n".join(lines).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-per-cli", type=int, default=350, help="spend ceiling per CLI, approved by the owner")
    ap.add_argument("--models", default="claude:sonnet,codex:gpt-5.6-terra")
    a = ap.parse_args()
    use = a.models.split(",")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    jobs = []
    for line in open(a.prompts):
        p = json.loads(line)
        for spec in use:
            rid = f"{p['id']}|{spec.split(':')[1] if spec.startswith('claude:') and spec != 'claude:sonnet' else spec.split(':')[0]}"
            if rid not in have:
                jobs.append((rid, spec, p))
    calls = {s: 0 for s in use}
    lock = threading.Lock()
    neutral = tempfile.mkdtemp(prefix="realuse-")
    fh = out.open("a")

    def one(job):
        rid, spec, p = job
        with lock:
            if calls[spec] >= a.max_per_cli:
                return
            calls[spec] += 1
        last = Path(neutral) / (rid.replace("|", "_") + ".txt")
        try:
            r = subprocess.run(CLIS[spec](p["prompt"], str(last)), capture_output=True, text=True, timeout=300,
                               cwd=neutral, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            print(f"timeout {rid}", file=sys.stderr)
            return
        text = clean(spec, last.read_text() if last.exists() else r.stdout)
        if r.returncode != 0 or len(text.split()) < 15:
            print(f"failed {rid}: {(r.stderr or r.stdout)[:160]!r}", file=sys.stderr)
            return
        rec = {"id": rid, "lang": p["lang"], "label": "ai", "scenario": p["scenario"],
               "instruction": p["instruction"], "model": spec, "prompt": p["prompt"], "text": text}
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print(f"calls {calls}; output {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
