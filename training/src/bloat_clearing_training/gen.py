"""Gap generation: only what the existing datasets lack (2026 models, German, and
AI-polished human text with a known edit ratio).

Modes:
    mirror   for each human record, a new text on the same topic and of similar length
    polish   for each human record, a revision at a requested intensity; the word
             edit ratio against the original is recorded, and the token labels come
             from the diff (labels.py)
    fresh    answers to a prompt file, one per line

Backends:
    vllm        open models on a rented GPU (pip install '.[gen]' on that box)
    openrouter  a small frontier sample; needs OPENROUTER_API_KEY

Every run prints an estimate first and stops at --max-usd, counted from the token
usage the backend reports and the prices in configs/prices.yaml.

    uv run python -m bloat_clearing_training.gen --mode mirror --backend openrouter \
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

PROMPTS = {
    "mirror": {
        "en": "Write a text of about {words} words on the same subject as the passage below, in the same genre. Write your own text; do not copy or summarise the passage.\n\nPassage:\n{text}",
        "de": "Schreibe einen Text von etwa {words} Wörtern zum selben Thema wie der folgende Abschnitt und in derselben Textsorte. Schreibe einen eigenen Text; kopiere oder fasse den Abschnitt nicht zusammen.\n\nAbschnitt:\n{text}",
    },
    "polish": {
        "light": {
            "en": "Please fix any errors in this paragraph and smooth the wording where needed. Keep the meaning and the language. Return only the paragraph.\n\n{text}",
            "de": "Bitte korrigiere Fehler in diesem Absatz und glätte die Formulierung, wo nötig. Behalte Inhalt und Sprache bei. Gib nur den Absatz zurück.\n\n{text}",
        },
        "medium": {
            "en": "Please polish this paragraph to improve clarity and flow. Keep the meaning and the language. Return only the paragraph.\n\n{text}",
            "de": "Bitte überarbeite diesen Absatz, damit er klarer und flüssiger wird. Behalte Inhalt und Sprache bei. Gib nur den Absatz zurück.\n\n{text}",
        },
        "heavy": {
            "en": "Rewrite this paragraph in clear, modern prose for today's readers. Keep the meaning and the language. Return only the paragraph.\n\n{text}",
            "de": "Schreibe diesen Absatz in klarer, moderner Prosa für heutige Leser neu. Behalte Inhalt und Sprache bei. Gib nur den Absatz zurück.\n\n{text}",
        },
    },
}


def prices() -> dict:
    p = Path(__file__).resolve().parents[2] / "configs" / "prices.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def build_jobs(args) -> list[dict]:
    rng = random.Random(args.seed)
    jobs = []
    if args.mode == "fresh":
        for i, line in enumerate(Path(args.input).read_text().splitlines()):
            if line.strip():
                jobs.append({"prompt": line.strip(), "lang": args.lang, "domain": "fresh", "src": None, "n": i})
    else:
        rows = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r["label"] == "human" and r["lang"] == args.lang]
        rng.shuffle(rows)
        for i, r in enumerate(rows[: args.limit]):
            words = len(r["text"].split())
            if args.mode == "mirror":
                p = PROMPTS["mirror"][args.lang].format(words=words, text=r["text"])
            else:
                level = rng.choice(["light", "medium", "heavy"])
                p = PROMPTS["polish"][level][args.lang].format(text=r["text"])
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


def run_openrouter(jobs, models, args, out) -> None:
    from openai import OpenAI

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
    table = prices().get("openrouter", {})
    spent = 0.0
    for i, job in enumerate(jobs):
        model = models[i % len(models)]
        price = table.get(model)
        if price is None:
            sys.exit(f"no price for {model} in configs/prices.yaml; add it before spending")
        resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": job["prompt"]}], temperature=args.temperature)
        u = resp.usage
        spent += (u.prompt_tokens * price["in"] + u.completion_tokens * price["out"]) / 1e6
        out.write(json.dumps(record(job, model, resp.choices[0].message.content, args.mode), ensure_ascii=False) + "\n")
        out.flush()
        if spent >= args.max_usd:
            print(f"stopped at ${spent:.2f} after {i + 1} jobs (cap {args.max_usd})", file=sys.stderr)
            return
    print(f"done: {len(jobs)} jobs, ${spent:.2f}", file=sys.stderr)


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
    ap.add_argument("--backend", choices=["vllm", "openrouter"], required=True)
    ap.add_argument("--models", required=True, help="comma-separated; jobs are spread round-robin")
    ap.add_argument("--input", required=True)
    ap.add_argument("--lang", choices=["en", "de"], required=True)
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
    if args.backend == "openrouter":
        table = prices().get("openrouter", {})
        est = sum((in_tok * table[m]["in"] + out_tok * table[m]["out"]) / 1e6 / len(models) for m in models if m in table)
        print(f"estimated ${est:.2f} at listed prices, cap ${args.max_usd}", file=sys.stderr)
    if args.dry_run:
        return
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as out:
        (run_openrouter if args.backend == "openrouter" else run_vllm)(jobs, models, args, out)


if __name__ == "__main__":
    main()
