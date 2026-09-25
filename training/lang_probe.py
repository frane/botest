# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml", "openai>=1.50", "datasets>=3.0", "huggingface_hub>=0.30", "pyarrow"]
# ///
"""One generation per model per language, to find out which generators can actually
write the language before a round pays them to do it at scale.

A model that answers a Spanish prompt in English, or refuses, or returns forty words
when asked for three hundred, is not a Spanish generator, and 4000 jobs sent to it are
4000 wasted jobs. This is the cheapest possible check: one call each.

    uv run lang_probe.py --langs es,pt --out runs/v1/lang_probe.jsonl
    uv run lang_probe.py --dry-run          # prints the call count and the cost, spends nothing

Written as a table: language, model, whether the text came back in the language, the
word count, and the first line of any refusal.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from botest_training import sources as S  # noqa: E402
from botest_training.gen import prompts_for  # noqa: E402
from botest_training.sources import looks_like  # noqa: E402
from lang_dry import LANG_SOURCES, mean_price  # noqa: E402

ROUTER = "https://router.huggingface.co/v1"


def one_row(lang: str) -> dict | None:
    """A single human row for the language, from the first source that answers."""
    for name in LANG_SOURCES[lang]:
        src = S.SOURCES.get(name)
        if src is None:
            continue
        try:
            for r in itertools.islice(src.load(1, 0), 1):
                return r
        except Exception:
            continue
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(LANG_SOURCES))
    ap.add_argument("--models", default="configs/hf_models.txt")
    ap.add_argument("--out", default="runs/v1/lang_probe.jsonl")
    # Same budget gen.py uses. A smaller one makes reasoning models look like they
    # cannot write the language, when they have simply spent the budget thinking.
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    models = [m for m in (here / args.models).read_text().strip().split(",") if m]
    langs = args.langs.split(",")
    calls = len(models) * len(langs)
    pi, po = mean_price(here / args.models)
    est = calls * (1200 * pi + args.max_tokens * po) / 1e6
    print(f"{calls} calls ({len(models)} models x {len(langs)} languages), about ${est:.2f}", file=sys.stderr)
    if args.dry_run:
        return

    import yaml
    from openai import OpenAI

    # The router pins a provider per model, and reasoning models need the switch that
    # keeps them from spending the whole budget on thinking: both live in prices.yaml
    # and gen.py sends them, so the probe has to send them too or it measures nothing.
    prices = yaml.safe_load((here / "configs" / "prices.yaml").read_text())["hf"]
    client = OpenAI(base_url=ROUTER, api_key=os.environ["HF_TOKEN"])
    out = here / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    print("| lang | model | in language | words | note |")
    print("|---|---|---|---|---|")
    with out.open("a") as fh:
        for lang in langs:
            row = one_row(lang)
            if row is None:
                print(f"| {lang} | - | - | - | no human row available |")
                continue
            words = len(row["text"].split()) or len(row["text"]) // 3
            prompt = prompts_for(lang)["train"]["mirror"].format(words=words, text=row["text"])
            for model in models:
                note, text = "", ""
                t0 = time.time()
                price = prices.get(model, {})
                name = f"{model}:{price['provider']}" if price.get("provider") else model
                try:
                    r = client.chat.completions.create(
                        model=name,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=price.get("max_tokens", args.max_tokens),
                        temperature=0.8,
                        extra_body=price.get("extra") or None,
                    )
                    choice = r.choices[0]
                    text = (choice.message.content or "").strip()
                    if not text and choice.finish_reason == "length":
                        note = "no text: budget spent before answering"
                except Exception as e:
                    note = f"{type(e).__name__}: {str(e)[:60]}"
                ok = bool(text) and looks_like(lang, text)
                n = len(text.split()) if lang not in ("zh", "ja", "ko") else len(text)
                fh.write(json.dumps({"lang": lang, "model": model, "ok": ok, "n": n,
                                     "secs": round(time.time() - t0, 1), "note": note,
                                     "text": text[:400]}, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"| {lang} | {model} | {'yes' if ok else 'NO'} | {n} | {note} |", flush=True)


if __name__ == "__main__":
    main()
