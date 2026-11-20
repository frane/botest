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


#: Counts that accumulate across resumed runs into the same output file. `usd` does not:
#: the spend ledger beside the output is already cumulative, and adding it twice is how a
#: budget ends up overstated.
ACCUMULATED = ("kept", "too_short", "failed")

#: How much longer to ask for than you want, because models undershoot a length request.
#: Measured, not assumed: see the note in build_jobs.
LENGTH_OVERASK = 1.3


def write_gen_stats(path: Path, **counts) -> dict:
    """Record what a generation run kept and what it threw away, beside its output.

    Resuming into the same file adds to the counts of the runs before it, so the file
    describes the corpus rather than the last attempt at it."""
    prior = {}
    if path.exists():
        try:
            prior = json.loads(path.read_text())
        except ValueError:
            prior = {}
    merged = dict(counts)
    for k in ACCUMULATED:
        merged[k] = counts.get(k, 0) + prior.get(k, 0)
    merged["runs"] = prior.get("runs", 0) + 1
    path.write_text(json.dumps(merged, indent=2) + "\n")
    return merged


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
        # `chat` is optional: a language without it simply has no assistant-register data
        # yet, which is a gap to report rather than a reason to refuse every other mode.
        for extra in ("social", "mail"):
            if extra in d[section] and (
                "{topic}" not in d[section][extra] or "{words}" not in d[section][extra]
            ):
                raise SystemExit(f"{p}: {section}.{extra} must use {{topic}} and {{words}}")
        if "chat" in d[section] and (
            "{question}" not in d[section]["chat"] or "{words}" not in d[section]["chat"]
        ):
            raise SystemExit(f"{p}: {section}.chat must use {{words}} and {{question}}")
        for level in ("light", "medium", "heavy"):
            if "{text}" not in d[section]["polish"][level]:
                raise SystemExit(f"{p}: {section}.polish.{level} must use {{text}}")
    return d


def prices() -> dict:
    p = Path(__file__).resolve().parents[2] / "configs" / "prices.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


#: How much of a run keeps the model's default voice. The rest carries a directive.
#:
#: Every generated document in this corpus up to round 10 was a model writing in its
#: own default register: mode varied, but nothing ever said *how* to write. Real
#: requests are full of how - write it simply, write it for someone whose second
#: language this is, just ask them these five things - and a detector trained only on
#: the default voice treats the rest as human. The case that exposed it was a German
#: enquiry to a fence contractor, 59% questions, written on the instruction "simple
#: German for a Polish non-native speaker", scored 0.00 by rounds 9 and 10 alike
#: against generated mail whose median question density is 0%.
DEFAULT_STYLE_SHARE = 0.5


def pick_styles(templates: dict, rng: random.Random, n: int, wanted: str) -> list[str]:
    """One style name per job, `default` for at most DEFAULT_STYLE_SHARE of them.

    A language whose prompt file has no `styles` block gets `default` throughout and
    the caller says so, the same way a missing `chat` section is reported as a gap
    rather than quietly filled in.
    """
    available = list((templates.get("styles") or {}).keys())
    if wanted and wanted != "all":
        asked = [s.strip() for s in wanted.split(",") if s.strip()]
        missing = [s for s in asked if s not in available]
        if missing:
            raise SystemExit(f"no prompt for style(s) {', '.join(missing)} in this language")
        # Naming styles explicitly means "generate these", not "mix these with the
        # default voice". `all` is the mixed corpus with its control half; a named list
        # is a targeted top-up, and silently making half of it default would halve the
        # yield of the register someone asked for by name.
        return [rng.choice(asked) for _ in range(n)]
    if not available:
        return ["default"] * n
    out = []
    for _ in range(n):
        out.append("default" if rng.random() < DEFAULT_STYLE_SHARE else rng.choice(available))
    return out


def apply_styles(jobs: list[dict], templates: dict, rng: random.Random, args) -> list[dict]:
    """Append a style directive to each prompt and record which one.

    Applied to every mode rather than to `social` and `mail` alone. A `polish` pass
    told to simplify, or a `chat` answer told to ask back, is as much a register this
    corpus has never contained as an enquiry email is - and the fault being fixed is
    general: up to round 10 the instruction never said *how* to write, in any mode.
    """
    styles = pick_styles(templates, rng, len(jobs), getattr(args, "styles", ""))
    for job, s in zip(jobs, styles):
        job["style"] = s
        if s != "default":
            job["prompt"] = job["prompt"] + " " + templates["styles"][s]
    return jobs


def build_jobs(args) -> list[dict]:
    rng = random.Random(args.seed)
    templates = prompts_for(args.lang)[getattr(args, "prompt_set", "train")]
    jobs = []
    if args.mode in ("social", "mail"):
        # A model writing for a person in its own voice, from a topic rather than from a
        # finished human text. The registers people actually paste in - a post, an email -
        # and the two this project had no generated example of in any language.
        rows = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
        rng.shuffle(rows)
        for i, r in enumerate(rows[: args.limit]):
            # The length comes from the human casual set of this language, sampled per
            # document, so the two sides match by construction rather than by luck.
            #
            # Asked for exactly that, models deliver 15-25% less: across 4,539 documents
            # in nine languages the generated median came out at 39 words against the
            # humans' 46, and 34% fell under the thirty-word floor against 16% of the
            # human side. That is the same length confound as before with its sign
            # flipped. The request is raised so the delivered length is the wanted one;
            # the factor is measured from those documents, not guessed.
            want = int(r.get("words", 60) * LENGTH_OVERASK)
            p = templates[args.mode].format(topic=r["topic"], words=want)
            jobs.append({"prompt": p, "lang": args.lang,
                         "domain": "casual" if args.mode == "social" else "correspondence",
                         "src": None, "n": i, "level": None})
        return apply_styles(jobs, templates, rng, args)[: args.limit]
    if args.mode == "chat":
        # A model answering a real question in its own voice, which is the one thing the
        # mirror and polish modes cannot produce: both of them hand the model a finished
        # human text and ask it to match that text's genre. The negative for each of these
        # is the human answer the same question actually got, before 2022, so the classes
        # differ by author and not by task, topic or register.
        rows = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
        rng.shuffle(rows)
        for i, r in enumerate(rows[: args.limit]):
            p = templates["chat"].format(words=r["reference_words"], question=r["question"])
            jobs.append({"prompt": p, "lang": args.lang, "domain": r.get("domain", "forum"),
                         "src": {"group": r["group"], "text": r["reference"]}, "n": i, "level": None})
        return apply_styles(jobs, templates, rng, args)[: args.limit]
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
                # Light edits are the weak class: human text a model barely touched is
                # caught four to six times in ten, against nine in ten for text a model
                # wrote. Being able to ask for that band alone is how it gets fixed.
                level = getattr(args, "polish_level", "") or rng.choice(["light", "medium", "heavy"])
                p = templates["polish"][level].format(text=r["text"])
            jobs.append({"prompt": p, "lang": args.lang, "domain": r["domain"], "src": r, "n": i,
                         "level": None if args.mode == "mirror" else level})
    return apply_styles(jobs, templates, rng, args)[: args.limit]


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
    # Which style directive produced this row, so recall can be reported per style
    # rather than pooled. Pooling is how the enquiry gap stayed invisible: the mail
    # register looked fully covered while containing no questions at all.
    if job.get("style"):
        r["style"] = job["style"]
    return r


THINK = __import__("re").compile(r"<think>.*?</think>", __import__("re").S)
_re = __import__("re")

#: Reasoning that leaked into the answer, caught at the start where it appears.
LEAK = _re.compile(r"^(the user|user wants|we need to|okay,|ok,|let me|i need to|der nutzer|der benutzer)", _re.I)

#: The model repeating our instruction back instead of writing. This matched English and
#: German openers only, and only at the start, so 2,720 generated rows across eight
#: languages kept phrases like "aqui tienes", "voici", "berikut" and "fragmento original"
#: - 7.8% of Indonesian, 4.8% of French, 4.2% of Polish. A detector trained on those
#: learns the wording of our own prompts, which is an artefact that transfers to nothing.
#: Matched anywhere in the text, because a model often leads with the answer and signs off
#: with the echo.
PROMPT_ECHO = _re.compile(
    r"(?:^|[\s\u201c\"(])(?:"
    r"here(?:'s| is) (?:the|a|an|your)\s+(?:text|passage|version|rewrite|revision|email|post)"
    r"|aqu[ií] tienes|aqu[ií] est[áa]|ec[co]{2} (?:il|la|un)"
    r"|voici (?:le|la|un|une)|hier ist (?:der|die|das|ein)"
    r"|oto |berikut (?:ini )?(?:adalah )?|i[sş]te |aqui est[áa]"
    r"|(?:el |la )?(?:fragmento|texto|pasaje) original"
    r"|original (?:passage|text|fragment|version)"
    r"|passage (?:original|fourni)|texte original"
    r"|urspr[üu]nglich\w* (?:text|passage|fassung)"
    r"|testo originale|tekst origineel|oryginalny tekst|orijinal metin|teks asli"
    r"|texto fornecido|il testo fornito"
    r")",
    _re.I,
)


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
        if choice.finish_reason == "length" or LEAK.match(text) or PROMPT_ECHO.search(text):
            text = ""
        usable = bool(text) and long_enough(text, job["lang"])
        with lock:
            state["spent"] += cost
            ledger.write_text(f"{state['spent']:.6f}\n")
            if state["spent"] >= args.max_usd:
                state["stop"] = True
            if usable:
                misses[model] = 0
                out.write(json.dumps(record(job, model, text, args.mode), ensure_ascii=False) + "\n")
                out.flush()
                state["done"] += 1
            else:
                # Paid for and thrown away: worth counting, because a prompt that makes
                # a model answer in two sentences wastes half a round's budget quietly.
                state["short"] += 1
                # And counted against the model, which is what this loop got wrong for
                # eleven days. The streak used to reset on any HTTP 200, so a provider
                # answering in two seconds with an empty string was indistinguishable
                # from a healthy one: it never raised, never accumulated a miss, and
                # could never be dropped. Round 11 spent eleven days on five of twelve
                # models that returned nothing, finishing one file every one to six days
                # against the thirty minutes the first file took. A model that answers
                # but says nothing is a dead model, and the streak has to see it.
                misses[model] = misses.get(model, 0) + 1
                if misses[model] >= DROP_AFTER and model not in dropped and len(dropped) + 1 < len(models):
                    dropped.add(model)
                    print(f"dropping {model} after {misses[model]} unusable answers in a row", file=sys.stderr)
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
    # Beside the output rather than only on stderr. Japanese and Chinese ended up with a
    # third of the generated rows of every other language, and the question of whether
    # that was refusals, short answers or a spend cap could not be answered afterwards,
    # because the only record of it had scrolled past. A run that costs money should not
    # be the only place its own drop counts exist.
    write_gen_stats(
        Path(out.name + ".stats"),
        lang=args.lang,
        mode=args.mode,
        jobs=len(jobs),
        requested=len(todo),
        kept=state["done"],
        too_short=state["short"],
        failed=state["failed"],
        usd=round(state["spent"], 6),
        cap_usd=args.max_usd,
        stopped_at_cap=state["stop"],
        models_dropped=sorted(dropped),
    )


#: An empty directory to run the agent CLIs from; see the cwd note in `run_cli`.
NEUTRAL_CWD = __import__("tempfile").mkdtemp(prefix="botest-gen-")

#: Print-mode invocation per local agent CLI. These are agent CLIs, not completion
#: endpoints: each one will happily spend a turn looking around the working directory if
#: the prompt lets it, so every entry is the narrowest non-interactive form the CLI has.
#: Grok and Gemini were added after measuring that the frontier held-out sets were
#: Claude-only - 24,374 Claude documents against 936 GPT, 48 Gemini and 0 Grok - which
#: made "frontier recall" a claim about one model family wearing three families' clothes.
CLI_ARGS = {
    "agy": lambda model, prompt: ["agy", "--model", model, f"-p={prompt}"],
    "claude": lambda model, prompt: ["claude", "-p", "--model", model, prompt],
    "codex": lambda model, prompt: ["codex", "exec", "--skip-git-repo-check", "-m", model, prompt],
    "gemini": lambda model, prompt: ["gemini", "-p", prompt, "-m", model, "--approval-mode", "plan"],
    "grok": lambda model, prompt: ["grok", "-p", prompt, "-m", model, "--output-format", "plain"],
    # Mistral Vibe. --max-turns 1 because it is an agent loop by default and a mirror
    # job is one answer, not a task; --workdir is set by the neutral-cwd rule below.
    # Mistral Vibe, model mistral-medium-3.5. --max-turns 1 because it is an agent loop
    # by default and a mirror job is one answer, not a task.
    #
    # --max-price is a per-CALL ceiling, not a run total:
    # each job is its own session, so the run total is this times the job count, and the
    # run is paced one language at a time with the spend checked in between. A call uses
    # about 8,900 tokens - 8,240 of them input, because the harness sends its whole
    # system prompt every time - which at this model's listed rates is about half a cent;
    # a $0.02 cap nonetheless aborted with `Stopped: price_limit`, so Vibe's own
    # accounting is stricter than that arithmetic and the cap is set from what aborts,
    # not from what the rate card says. "default"
    # means the alias the local config already resolves to, which is what the login set.
    # --output text, never json: json mode emits a `reasoning` entry holding the model's
    # German deliberation about the prompt, which would land in the document and teach a
    # detector our own instructions.
    "vibe": lambda model, prompt: ["vibe", "-p", prompt,
                                   *(() if model == "default" else ("--model", model)),
                                   "--output", "text", "--max-turns", "1",
                                   "--max-price", os.environ.get("BOTEST_VIBE_MAX_PRICE", "0.05"),
                                   "--workdir", NEUTRAL_CWD],
}
PREAMBLE = __import__("re").compile(r"^(here('s| is)|hier ist|sure[,.]|certainly[,.]|below is|the following)\b.*[:：]\s*$", __import__("re").I)
CODEX_NOISE = __import__("re").compile(r"^(\[|--------|user\b|thinking\b|codex\b|tokens used|reasoning|session id|hook:|workdir|model:|provider:|approval:|sandbox:)", __import__("re").I)


def run_cli(jobs, models, args, out) -> None:
    """Local agent CLIs in print mode. No token billing, so the limit is wall time."""
    import subprocess
    import threading
    import time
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
        if args.delay:
            time.sleep(args.delay)
        spec = models[i % len(models)]
        cli, model = spec.split(":", 1)
        rid = "gen-" + args.mode + "-" + hashlib.sha1(f"{spec}\x1f{job['prompt']}".encode()).hexdigest()[:16]
        if rid in have:
            return
        try:
            # Run from an empty directory. These are agent CLIs: started inside this
            # repository they read its CLAUDE.md and project instructions and act on
            # them, and the first Grok probe duly opened its answer with two sentences
            # about starting a peer-chat waiter before writing the paragraph. That text
            # is this repository's own instructions bleeding into documents we then train
            # a detector on, which teaches it our scaffolding rather than the model's
            # writing. An empty cwd gives every family the same blank context.
            r = subprocess.run(CLI_ARGS[cli](model, job["prompt"]), capture_output=True,
                               text=True, timeout=args.cli_timeout, cwd=NEUTRAL_CWD)
        except subprocess.TimeoutExpired:
            with lock:
                state["failed"] += 1
            return
        text = clean(cli, r.stdout)
        if r.returncode != 0 or not text or not long_enough(text, job["lang"]) or LEAK.match(text) or PROMPT_ECHO.search(text):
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
    ap.add_argument("--mode", choices=["mirror", "polish", "fresh", "chat", "social", "mail"], required=True)
    ap.add_argument("--styles", default="",
                    help="style directives to sample on top of the mode: 'all', or a comma list "
                         "(simple, nonnative, enquiry, formal, terse, warm, structured). Empty "
                         "keeps the default voice everywhere, which is what rounds 1-10 did.")
    ap.add_argument("--polish-level", default="", choices=["", "light", "medium", "heavy"],
                    help="force one polish intensity instead of drawing one per document")
    ap.add_argument("--backend", choices=["cli", "hf", "vllm", "openrouter"], required=True)
    ap.add_argument("--cli-timeout", type=int, default=300, help="seconds per CLI call")
    # Pacing, for a CLI whose plan is small. The GPT run managed 289 documents in under
    # two hours and then rejected everything for the rest of the night; Gemini's
    # allowance is smaller still, so the useful knob is requests per hour, not workers.
    ap.add_argument("--delay", type=float, default=0.0,
                    help="seconds to wait before each CLI call, per worker; paces a small plan")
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
