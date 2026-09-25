"""Gap generation: only what the existing datasets lack (2026 models, German, and
AI-polished human text with a known edit ratio).

Modes:
    mirror   for each human record, a new text on the same topic and of similar length
    polish   for each human record, a revision at a requested intensity; the word
             edit ratio against the original is recorded, and the token labels come
             from the diff (labels.py)
    fresh    answers to a prompt file, one per line

Backends:
    cli         local agent CLIs in print mode (agy, claude, codex), one process per
                job. Closed frontier models, paid by the local subscriptions rather
                than per token, so no USD cap applies. Models are given as
                "<cli>:<model>", for example "agy:gemini-3.1-pro-high,claude:opus".
    hf          2026 open-weights models through the Hugging Face inference router,
                billed to the HF account; uses the local HF token
    vllm        open models on a rented GPU (pip install '.[gen]' on that box)
    openrouter  a small frontier sample of closed models; needs OPENROUTER_API_KEY

Every run prints an estimate first and stops at --max-usd, counted from the token
usage the backend reports and the prices in configs/prices.yaml.

    uv run python -m botest_training.gen --mode mirror --backend openrouter \
        --models anthropic/claude-sonnet-4.5 --input runs/v1/data/train.jsonl --lang de \
        --limit 500 --max-usd 20 --out runs/v1/gen/mirror_de.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import yaml

from .labels import word_edit_ratio
from .sources import NO_SPACES


def long_enough(text: str, lang: str) -> bool:
    """Twenty words, or sixty characters where words are not separated by spaces.

    Counting Chinese or Japanese in whitespace-separated words rejects almost every
    generation, because there is about one of them per paragraph."""
    return len(text) >= 60 if lang in NO_SPACES else len(text.split()) >= 20

# Prompts live in training/prompts/<lang>.yaml, one file per language, so adding a
# language is adding data rather than editing code. Each file has `train` and
# `heldout` sections; held-out evaluation uses different instructions so the eval does
# not reward a model that memorised one prompt shape.
PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


def prompt_languages() -> list[str]:
    return sorted(p.stem for p in PROMPT_DIR.glob("*.yaml"))


def prompts_for(lang: str) -> dict:
    p = PROMPT_DIR / f"{lang}.yaml"
    if not p.exists():
        raise SystemExit(f"no prompts for {lang}: write {p} (see prompts/README.md)")
    d = yaml.safe_load(p.read_text())
    for section in ("train", "heldout"):
        if "{text}" not in d[section]["mirror"] or "{words}" not in d[section]["mirror"]:
            raise SystemExit(f"{p}: {section}.mirror must use {{words}} and {{text}}")
        for level in ("light", "medium", "heavy"):
            if "{text}" not in d[section]["polish"][level]:
                raise SystemExit(f"{p}: {section}.polish.{level} must use {{text}}")
    return d


def prices() -> dict:
    p = Path(__file__).resolve().parents[2] / "configs" / "prices.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def build_jobs(args) -> list[dict]:
    rng = random.Random(args.seed)
    templates = prompts_for(args.lang)[getattr(args, "prompt_set", "train")]
    jobs = []
    if args.mode == "fresh":
        for i, line in enumerate(Path(args.input).read_text().splitlines()):
            if line.strip():
                jobs.append({"prompt": line.strip(), "lang": args.lang, "domain": "fresh", "src": None, "n": i})
    else:
        rows = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r["label"] == "human" and r["lang"] == args.lang]
        if args.domain:
            keep = set(args.domain.split(","))
            rows = [r for r in rows if r["domain"] in keep]
        rng.shuffle(rows)
        for i, r in enumerate(rows[: args.limit]):
            words = len(r["text"].split())
            if args.mode == "mirror":
                opening = " ".join(r["text"].split()[: max(12, words // 5)]) if args.prompt_set == "heldout" else r["text"]
                p = templates["mirror"].format(words=words, text=opening)
            else:
                level = rng.choice(["light", "medium", "heavy"])
                p = templates["polish"][level].format(text=r["text"])
            jobs.append({"prompt": p, "lang": args.lang, "domain": r["domain"], "src": r, "n": i,
                         "level": None if args.mode == "mirror" else level})
    return jobs[: args.limit]


def record(job: dict, model: str, text: str, mode: str) -> dict:
    text = " ".join(text.split())
    rid = hashlib.sha1(f"{model}\x1f{job['prompt']}".encode()).hexdigest()[:16]
    group = job["src"]["group"] if job["src"] else f"gen-{rid}"
    r = {
        "id": f"gen-{mode}-{rid}",
        "group": group,
        "lang": job["lang"],
        "label": "polished" if mode == "polish" else "ai",
        "domain": job["domain"],
        "source": f"gen/{mode}",
        "model": model,
        "text": text,
    }
    if mode == "polish":
        r["human_text"] = job["src"]["text"]
        r["edit_ratio"] = round(word_edit_ratio(job["src"]["text"], text), 4)
        r["polish_level"] = job["level"]
    return r


THINK = __import__("re").compile(r"<think>.*?</think>", __import__("re").S)
LEAK = __import__("re").compile(r"^(the user|user wants|we need to|okay,|ok,|let me|i need to|der nutzer|der benutzer)", __import__("re").I)


def run_api(jobs, models, args, out, backend: str) -> None:
    """OpenAI-compatible APIs, with parallel requests and a hard spending cap."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from openai import OpenAI

    if backend == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            sys.exit("OPENROUTER_API_KEY is not set")
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
    else:
        from huggingface_hub import get_token

        key = os.environ.get("HF_TOKEN") or get_token()
        if not key:
            sys.exit("no Hugging Face token; run `hf auth login`")
        client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=key)
    table = prices().get(backend, {})
    table = table if all(m in table for m in models) else prices().get(backend+"_heldout", {})
    for m in models:
        if m not in table:
            sys.exit(f"no price for {m} under {backend} in configs/prices.yaml; add it before spending")
    lock = threading.Lock()
    state = {"spent": 0.0, "done": 0, "failed": 0, "short": 0, "stop": False}
    # A provider that has stopped answering costs three timeouts a job, nine minutes
    # each time, for as long as the run lasts. After this many failures in a row a
    # model is dropped from the rotation and the run carries on with the rest.
    DROP_AFTER = 5
    misses: dict[str, int] = {}
    dropped: set[str] = set()
    # Resume: jobs whose record already sits in the output file are skipped.
    have = set()
    if Path(out.name).exists():
        for line in Path(out.name).read_text().splitlines():
            try:
                have.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass

    def job_id(i: int, job: dict) -> str:
        model = models[i % len(models)]
        return f"gen-{args.mode}-" + hashlib.sha1(f"{model}\x1f{job['prompt']}".encode()).hexdigest()[:16]

    todo = [(i, j) for i, j in enumerate(jobs) if job_id(i, j) not in have]
    # The spend of earlier runs into the same file counts against this run's cap.
    ledger = Path(out.name + ".spend")
    if ledger.exists():
        state["spent"] = float(ledger.read_text().strip() or 0)
    if have:
        print(f"resuming: {len(jobs) - len(todo)} of {len(jobs)} jobs already done", file=sys.stderr)

    def one(i: int, job: dict):
        if state["stop"]:
            return None
        alive = [m for m in models if m not in dropped] or models
        model = alive[i % len(alive)]
        price = table[model]
        name = f"{model}:{price['provider']}" if backend == "hf" and price.get("provider") else model
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=name,
                    messages=[{"role": "user", "content": job["prompt"]}],
                    temperature=args.temperature,
                    # A model that thinks before answering needs room for both, or it
                    # returns an empty string and the job is paid for and wasted.
                    max_tokens=price.get("max_tokens", args.max_tokens),
                    timeout=180,
                    extra_body=price.get("extra") or None,
                )
                break
            except Exception as e:  # noqa: BLE001 - network and provider errors are retried, then counted
                if attempt == 2:
                    with lock:
                        state["failed"] += 1
                        misses[model] = misses.get(model, 0) + 1
                        if misses[model] >= DROP_AFTER and model not in dropped and len(dropped) + 1 < len(models):
                            dropped.add(model)
                            print(f"dropping {model} after {misses[model]} failures in a row", file=sys.stderr)
                    print(f"failed {model}: {str(e)[:160]}", file=sys.stderr)
                    return None
        u = resp.usage
        cost = ((u.prompt_tokens if u else 0) * price["in"] + (u.completion_tokens if u else 0) * price["out"]) / 1e6
        choice = resp.choices[0]
        text = THINK.sub("", choice.message.content or "").strip()
        # Drop truncated answers and reasoning that leaked into the answer.
        if choice.finish_reason == "length" or LEAK.match(text):
            text = ""
        with lock:
            misses[model] = 0
            state["spent"] += cost
            ledger.write_text(f"{state['spent']:.6f}\n")
            if state["spent"] >= args.max_usd:
                state["stop"] = True
            if text and long_enough(text, job["lang"]):
                out.write(json.dumps(record(job, model, text, args.mode), ensure_ascii=False) + "\n")
                out.flush()
                state["done"] += 1
            else:
                # Paid for and thrown away: worth counting, because a prompt that makes
                # a model answer in two sentences wastes half a round's budget quietly.
                state["short"] += 1
        return cost

    with ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(one, i, j) for i, j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            f.result()
            if k % 200 == 0:
                print(
                f"{k}/{len(jobs)} jobs, {state['done']} kept, {state['short']} too short, "
                f"{state['failed']} failed, ${state['spent']:.2f}",
                file=sys.stderr,
            )
    print(
        f"{'stopped at cap' if state['stop'] else 'done'}: {state['done']} kept, {state['short']} too short, "
        f"{state['failed']} failed, ${state['spent']:.2f} (cap {args.max_usd})",
        file=sys.stderr,
    )


CLI_ARGS = {
    "agy": lambda model, prompt: ["agy", "--model", model, f"-p={prompt}"],
    "claude": lambda model, prompt: ["claude", "-p", "--model", model, prompt],
    "codex": lambda model, prompt: ["codex", "exec", "--skip-git-repo-check", "-m", model, prompt],
}
PREAMBLE = __import__("re").compile(r"^(here('s| is)|hier ist|sure[,.]|certainly[,.]|below is|the following)\b.*[:：]\s*$", __import__("re").I)
CODEX_NOISE = __import__("re").compile(r"^(\[|--------|user\b|thinking\b|codex\b|tokens used|reasoning|session id|hook:|workdir|model:|provider:|approval:|sandbox:)", __import__("re").I)


def run_cli(jobs, models, args, out) -> None:
    """Local agent CLIs in print mode. No token billing, so the limit is wall time."""
    import subprocess
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    for m in models:
        if ":" not in m or m.split(":", 1)[0] not in CLI_ARGS:
            sys.exit(f"cli models are '<cli>:<model>', got {m!r}; known CLIs: {', '.join(CLI_ARGS)}")
    lock = threading.Lock()
    state = {"done": 0, "failed": 0}
    have = set()
    if Path(out.name).exists():
        for line in Path(out.name).read_text().splitlines():
            try:
                have.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass

    def clean(cli: str, text: str) -> str:
        if cli == "codex":
            # codex exec prints a session header and progress lines around the answer.
            text = "\n".join(l for l in text.splitlines() if not CODEX_NOISE.match(l.strip()))
        text = THINK.sub("", text).strip()
        # Some CLIs announce the answer before giving it.
        lines = text.splitlines()
        while lines and (PREAMBLE.match(lines[0].strip()) or not lines[0].strip()):
            lines.pop(0)
        return "\n".join(lines).strip()

    def one(i: int, job: dict):
        spec = models[i % len(models)]
        cli, model = spec.split(":", 1)
        rid = "gen-" + args.mode + "-" + hashlib.sha1(f"{spec}\x1f{job['prompt']}".encode()).hexdigest()[:16]
        if rid in have:
            return
        try:
            r = subprocess.run(CLI_ARGS[cli](model, job["prompt"]), capture_output=True, text=True, timeout=args.cli_timeout)
        except subprocess.TimeoutExpired:
            with lock:
                state["failed"] += 1
            return
        text = clean(cli, r.stdout)
        if r.returncode != 0 or not text or not long_enough(text, job["lang"]) or LEAK.match(text):
            with lock:
                state["failed"] += 1
                if state["failed"] <= 3 and r.returncode != 0:
                    print(f"{spec}: {(r.stderr or r.stdout)[:200]}", file=sys.stderr)
            return
        rec = record(job, spec, text, args.mode)
        rec["id"] = rid
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            state["done"] += 1

    todo = [(i, j) for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(one, i, j) for i, j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            f.result()
            if k % 50 == 0:
                print(f"{k}/{len(jobs)} jobs, {state['done']} kept, {state['failed']} failed", file=sys.stderr)
    print(f"done: {state['done']} kept, {state['failed']} failed", file=sys.stderr)


def run_vllm(jobs, models, args, out) -> None:
    from vllm import LLM, SamplingParams

    sp = SamplingParams(temperature=args.temperature, max_tokens=1024)
    for model in models:
        mine = [j for i, j in enumerate(jobs) if models[i % len(models)] == model]
        llm = LLM(model=model, max_model_len=4096)
        tok = llm.get_tokenizer()
        prompts = [tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], tokenize=False, add_generation_prompt=True) for j in mine]
        for j, o in zip(mine, llm.generate(prompts, sp)):
            out.write(json.dumps(record(j, model, o.outputs[0].text, args.mode), ensure_ascii=False) + "\n")
        del llm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mirror", "polish", "fresh"], required=True)
    ap.add_argument("--backend", choices=["cli", "hf", "vllm", "openrouter"], required=True)
    ap.add_argument("--cli-timeout", type=int, default=300, help="seconds per CLI call")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--models", required=True, help="comma-separated; jobs are spread round-robin")
    ap.add_argument("--input", required=True)
    ap.add_argument("--lang", required=True, help="a language with a file in training/prompts/")
    ap.add_argument("--prompt-set", choices=["train", "heldout"], default="train",
                    help="heldout uses instruction wording that never appears in training")
    ap.add_argument("--domain", default=None, help="comma-separated domains to draw from, for targeted rounds")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--max-usd", type=float, default=10.0)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the job count and a cost estimate, spend nothing")
    args = ap.parse_args()

    models = args.models.split(",")
    jobs = build_jobs(args)
    in_tok = sum(len(j["prompt"]) for j in jobs) / 4
    out_tok = sum(len(j["src"]["text"]) / 4 if j["src"] else 400 for j in jobs)
    print(f"{len(jobs)} jobs, about {in_tok / 1e6:.2f}M input and {out_tok / 1e6:.2f}M output tokens", file=sys.stderr)
    if args.backend in ("openrouter", "hf"):
        # Same fallback the run uses: the held-out families have their own price list.
        table = prices().get(args.backend, {})
        if not all(m in table for m in models):
            table = prices().get(args.backend + "_heldout", {})
        est = sum((in_tok * table[m]["in"] + out_tok * table[m]["out"]) / 1e6 / len(models) for m in models if m in table)
        print(f"estimated ${est:.2f} at listed prices, cap ${args.max_usd}", file=sys.stderr)
    if args.dry_run:
        return
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as out:
        if args.backend == "cli":
            run_cli(jobs, models, args, out)
        elif args.backend == "vllm":
            run_vllm(jobs, models, args, out)
        else:
            run_api(jobs, models, args, out, args.backend)


if __name__ == "__main__":
    main()
