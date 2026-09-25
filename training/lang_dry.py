# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml", "datasets>=3.0", "huggingface_hub>=0.30", "pyarrow"]
# ///
"""Per-language cost estimate for the languages round, before anything is generated.

For each language it pulls a small sample of real human rows from that language's own
sources, measures what the mirror and polish prompts would cost on that sample at the
prices in `configs/prices.yaml`, and scales to the planned counts. It spends nothing:
no generation call is made.

    uv run lang_dry.py --langs es,pt,fr --sample 60
    uv run lang_dry.py                      # every language in the plan

The numbers are estimates of input and output tokens, so they are as good as the
assumption that a model returns about as many words as the passage it was given. That
assumption is written down here rather than hidden: `--out-ratio` changes it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from botest_training import sources as S  # noqa: E402
from botest_training.gen import prompts_for  # noqa: E402

# Mirrors and polished pairs per language. 4000 and 2500 would come to about 93 USD
# over fourteen languages, which leaves nothing for a second training run inside the
# remaining ceiling; 3000 and 1800 come to about 67.
PLAN_MIRROR = 3000
PLAN_POLISH = 1800

# Which sources each language draws its human side from, in order of preference.
LANG_SOURCES: dict[str, list[str]] = {
    "es": ["wiki_es_2021", "se_es", "mlsum_es", "eurlex_es_multi", "gutenberg_es_multi", "mc4_es"],
    "pt": ["wiki_pt_2021", "se_pt", "eurlex_pt_multi", "gutenberg_pt_multi", "mc4_pt"],
    "fr": ["wiki_fr_2021", "mlsum_fr", "eurlex_fr_multi", "gutenberg_fr_multi", "mc4_fr"],
    "de": ["wiki_de_2021", "mlsum_de", "eurlex_de_multi", "gutenberg_de_multi", "mc4_de"],
    "ru": ["wiki_ru_2021", "se_ru", "mlsum_ru", "mc4_ru"],
    "ja": ["wiki_ja_2021", "se_ja", "mc4_ja"],
    "zh": ["wiki_zh_2021", "mc4_zh"],
    "it": ["wiki_it_2021", "eurlex_it_multi", "gutenberg_it_multi", "mc4_it"],
    "nl": ["wiki_nl_2021", "eurlex_nl_multi", "gutenberg_nl_multi", "mc4_nl"],
    "pl": ["wiki_pl_2021", "eurlex_pl_multi", "mc4_pl"],
    "tr": ["wiki_tr_2021", "mlsum_tr", "mc4_tr"],
    "id": ["wiki_id_2021", "id_newspapers", "mc4_id"],
    "ko": ["wiki_ko_2021", "mc4_ko"],
    "ar": ["wiki_ar_2021", "mc4_ar"],
}


def sample_rows(lang: str, per_source: int) -> list[dict]:
    rows: list[dict] = []
    for name in LANG_SOURCES[lang]:
        src = S.SOURCES.get(name)
        if src is None:
            print(f"  {lang}: no source {name}", file=sys.stderr)
            continue
        try:
            got = list(itertools.islice(src.load(per_source, 0), per_source))
        except Exception as e:  # a source that cannot be reached is reported, not hidden
            print(f"  {lang}: {name} failed: {type(e).__name__}: {str(e)[:80]}", file=sys.stderr)
            continue
        print(f"  {lang}: {name} -> {len(got)}", file=sys.stderr)
        rows += got
    return rows


# Characters per token. English-like text runs about four; Chinese, Japanese and
# Korean run about one and a half, so counting them at four understates their cost by
# the better part of three times.
CHARS_PER_TOKEN = {"zh": 1.5, "ja": 1.5, "ko": 1.5}


def token_cost(rows: list[dict], lang: str, out_ratio: float) -> tuple[float, float, float, float]:
    """Mean input and output tokens for one mirror job and one polish job."""
    t = prompts_for(lang)["train"]
    cpt = CHARS_PER_TOKEN.get(lang, 4.0)
    mirror_in, polish_in, body = [], [], []
    for r in rows:
        words = len(r["text"].split()) or len(r["text"]) // 3
        mirror_in.append(len(t["mirror"].format(words=words, text=r["text"])) / cpt)
        polish_in.append(len(t["polish"]["medium"].format(text=r["text"])) / cpt)
        body.append(len(r["text"]) / cpt)
    mean = statistics.fmean
    return mean(mirror_in), mean(body) * out_ratio, mean(polish_in), mean(body) * out_ratio


def mean_price(models_file: Path) -> tuple[float, float]:
    import yaml

    prices = yaml.safe_load((models_file.parent / "prices.yaml").read_text())["hf"]
    names = [m for m in models_file.read_text().strip().split(",") if m]
    rows = [prices[m] for m in names if m in prices]
    if not rows:
        raise SystemExit(f"no price for any model in {models_file}")
    return (
        statistics.fmean(r["in"] for r in rows),
        statistics.fmean(r["out"] for r in rows),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(LANG_SOURCES))
    ap.add_argument("--sample", type=int, default=40, help="rows per source")
    ap.add_argument("--out-ratio", type=float, default=1.0, help="output tokens per input passage token")
    ap.add_argument("--price-in", type=float, default=None, help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="USD per million output tokens")
    ap.add_argument("--models", default="configs/hf_models.txt")
    ap.add_argument("--mirrors", type=int, default=PLAN_MIRROR)
    ap.add_argument("--polish", type=int, default=PLAN_POLISH)
    args = ap.parse_args()

    if args.price_in is None or args.price_out is None:
        # Jobs are spread round-robin over the model list, so the mean price over that
        # list is what a run actually pays.
        pi, po = mean_price(Path(__file__).resolve().parent / args.models)
        args.price_in = args.price_in if args.price_in is not None else pi
        args.price_out = args.price_out if args.price_out is not None else po

    print("| lang | sampled rows | mean words | mirror USD | polish USD | total USD |")
    print("|---|---|---|---|---|---|")
    total = 0.0
    for lang in args.langs.split(","):
        rows = sample_rows(lang, args.sample)
        if not rows:
            print(f"| {lang} | 0 | - | - | - | no source reachable |")
            continue
        mi, mo, pi, po = token_cost(rows, lang, args.out_ratio)
        mirror = args.mirrors * (mi * args.price_in + mo * args.price_out) / 1e6
        polish = args.polish * (pi * args.price_in + po * args.price_out) / 1e6
        words = statistics.fmean(len(r["text"].split()) for r in rows)
        total += mirror + polish
        print(f"| {lang} | {len(rows)} | {words:.0f} | {mirror:.2f} | {polish:.2f} | {mirror + polish:.2f} |")
    print(f"\nPlan: {args.mirrors} mirrors and {args.polish} polished pairs per language.")
    print(f"Prices assumed: ${args.price_in}/M input, ${args.price_out}/M output, "
          f"output ratio {args.out_ratio}. Total for the languages listed: ${total:.2f}.")


if __name__ == "__main__":
    main()
