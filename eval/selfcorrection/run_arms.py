# /// script
# requires-python = ">=3.11"
# dependencies = ["openai>=1.50", "huggingface_hub>=0.30", "pyyaml>=6"]
# ///
"""T3 arms: write an answer to each task, with and without our detector in the loop.

    A0  instruct baseline, one pass
    A1  A0 then a span rewrite guided by our flagged spans (negative control: this is
        the method the repair test already showed adds nothing)
    A2  plan-level rewrite: pull the content points out of A0, then write again from
        those points alone, conditioned on three human exemplars from the same domain.
        No detector anywhere in this arm.
    A3  A2 plus best-of-8 per attempt chosen by our margin and content fidelity, at
        most 3 iterations, stopping once the document sits below the 90th percentile
        of human texts in the same domain.

A3 against A2 is the contrast that isolates what the detector adds. A4 (base-model
continuation) runs separately on a GPU job.

    uv run eval/selfcorrection/run_arms.py --domain d1 --arm A0 --generator cli:claude:sonnet
"""

import argparse
import json
import os
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).parent
REPO = HERE.parent.parent
BIN = REPO / "target" / "release" / "bloat-clearing"
PRICES = REPO / "training" / "configs" / "prices.yaml"


def generate(spec: str, prompt: str, n: int = 1, temperature: float = 0.9) -> list[str]:
    """spec is cli:<cli>:<model> or hf:<model>."""
    kind, rest = spec.split(":", 1)
    if kind == "cli":
        cli, model = rest.split(":", 1)
        outs = []
        for _ in range(n):
            cmd = {
                "claude": ["claude", "-p", "--model", model, prompt],
                "agy": ["agy", "--model", model, f"-p={prompt}"],
                "codex": ["codex", "exec", "--skip-git-repo-check", "-m", model, prompt],
            }[cli]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            outs.append(" ".join(p.stdout.split()) if p.returncode == 0 else "")
        return outs
    from huggingface_hub import get_token
    from openai import OpenAI

    table = yaml.safe_load(PRICES.read_text())
    entry = (table.get("hf") or {}).get(rest) or (table.get("hf_heldout") or {}).get(rest)
    if entry is None:
        raise SystemExit(f"no price for {rest}; add it to configs/prices.yaml before spending")
    client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=os.environ.get("HF_TOKEN") or get_token())
    name = f"{rest}:{entry['provider']}" if entry.get("provider") else rest
    r = client.chat.completions.create(
        model=name, messages=[{"role": "user", "content": prompt}], temperature=temperature, n=1,
        max_tokens=1200, extra_body=entry.get("extra") or None,
    )
    return [" ".join((r.choices[0].message.content or "").split())]


def score(text: str, model_dir: str, calibration: str) -> dict:
    out = subprocess.run(
        [str(BIN), "score", "--lang", "en", "--format", "plain", "--model-dir", model_dir, "--calibration", calibration],
        input=text, capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def content_points(text: str, gen: str) -> str:
    p = f"List the factual content points of this passage as short bullets, no more than 8. Return only the bullets.\n\n{text}"
    return generate(gen, p)[0]


def exemplar_block(tasks: list[dict], exclude: str, k: int, rng: random.Random) -> str:
    pool = [t for t in tasks if t["id"] != exclude]
    picks = rng.sample(pool, min(k, len(pool)))
    return "\n\n".join(f"Example {i + 1}:\n{t['reference']}" for i, t in enumerate(picks))


PROMPT_A1 = (
    "Rewrite the passage below. A prose checker flagged these spans as reading generic or machine-written; "
    "change those and keep the rest.\n\nPassage:\n{text}\n\nFlagged spans:\n{spans}\n\nReturn only the passage."
)
PROMPT_A2 = (
    "Write a {words}-word answer to the task below, using only the content points listed. Do not look at any "
    "earlier draft. Match the voice and habits of the examples, which are real answers written by people.\n\n"
    "Task:\n{task}\n\nContent points:\n{points}\n\n{examples}\n\nReturn only the answer."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["d1", "d2"], required=True)
    ap.add_argument("--arm", choices=["A0", "A1", "A2", "A3"], required=True)
    ap.add_argument("--generator", required=True, help="cli:claude:sonnet or hf:<model id>")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--best-of", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--model-dir", default=str(REPO / "training/runs/v1/r5/model"))
    ap.add_argument("--calibration", default=str(REPO / "training/runs/v1/r5/model/calibration.json"))
    ap.add_argument("--human-percentile", type=float, default=0.90)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tasks = [json.loads(l) for l in (HERE / f"tasks_{args.domain}.jsonl").read_text().splitlines()]
    if args.split != "all":
        tasks = [t for t in tasks if t["split"] == args.split]
    tasks = tasks[: args.limit]
    rng = random.Random(1234)

    # Stop criterion for A3: the 90th percentile of human documents in this domain.
    human_scores = sorted(score(t["reference"], args.model_dir, args.calibration)["doc"]["score"] for t in tasks[:40])
    stop_at = human_scores[int(args.human_percentile * (len(human_scores) - 1))]

    prior = {}
    if args.arm in ("A1", "A2", "A3"):
        base = HERE / f"out_{args.domain}_A0.jsonl"
        if not base.exists():
            raise SystemExit("run A0 first: the later arms start from its draft")
        prior = {json.loads(l)["id"]: json.loads(l) for l in base.read_text().splitlines()}

    def one(t: dict) -> dict | None:
        rec = {"id": t["id"], "domain": t["domain"], "arm": args.arm, "generator": args.generator}
        if args.arm == "A0":
            text = generate(args.generator, t["prompt"])[0]
        elif args.arm == "A1":
            draft = prior[t["id"]]["text"]
            s = score(draft, args.model_dir, args.calibration)
            spans = [x for x in s["spans"] if x["level"] != "clean"][:6]
            listed = "\n".join(f'- "{x["text"]}"' for x in spans) or "- (none)"
            text = generate(args.generator, PROMPT_A1.format(text=draft, spans=listed))[0]
        else:
            points = content_points(prior[t["id"]]["text"], args.generator)
            prompt = PROMPT_A2.format(
                words=t["reference_words"], task=t["prompt"], points=points,
                examples=exemplar_block(tasks, t["id"], 3, rng),
            )
            if args.arm == "A2":
                text = generate(args.generator, prompt)[0]
            else:
                text, best = "", 1e9
                for it in range(args.iterations):
                    cands = generate(args.generator, prompt, n=args.best_of if args.generator.startswith("cli") else 1)
                    for c in [c for c in cands if c]:
                        sc = score(c, args.model_dir, args.calibration)["doc"]["score"]
                        if sc < best:
                            text, best = c, sc
                    rec["a3_iterations"] = it + 1
                    if best <= stop_at:
                        break
                rec["a3_best_score"] = round(best, 4)
        if not text or len(text.split()) < 30:
            return None
        s = score(text, args.model_dir, args.calibration)
        rec |= {"text": text, "our_score": s["doc"]["score"], "words": len(text.split())}
        return rec

    with ThreadPoolExecutor(args.workers) as ex:
        rows = [r for r in ex.map(one, tasks) if r]
    out = Path(args.out or HERE / f"out_{args.domain}_{args.arm}.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    mean = sum(r["our_score"] for r in rows) / max(1, len(rows))
    print(f"{args.arm} {args.domain}: {len(rows)} texts, mean our_score {mean:.3f}, human stop threshold {stop_at:.3f}")


if __name__ == "__main__":
    main()
