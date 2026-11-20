"""Fit per-language temperature and level thresholds on the validation split and
write the calibration JSON the Rust core reads.

For every token the model gives level logits; its genericness score is the
expected level / 3, and its logit is log(s / (1 - s)). Temperature T is fitted per
language so that sigmoid(logit / T) best matches the token's target score
(binary cross-entropy against the expected target level / 3). Sentence scores are
the mean of calibrated token scores, as in docs/scoring.md. The three thresholds
are then chosen per language to best reproduce each sentence's target level.

    uv run python -m botest_training.calibrate --ckpt runs/smoke/ckpt --data runs/smoke/data \
        --out runs/smoke/calibration.json --version smoke-0
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .labels import token_targets
from .train import device_auto

SENT = re.compile(r"(?<=[.!?])\s+")


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (p >= a) & (p < b if b < 1 else p <= b)
        if sel.any():
            total += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(total)


def collect(ckpt: str, rows: list[dict], max_len: int) -> list[dict]:
    """Per record: sentence spans with token score logits and token target scores."""
    dev = device_auto()
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForTokenClassification.from_pretrained(ckpt).to(dev).eval()
    levels = torch.arange(model.config.num_labels, dtype=torch.float32, device=dev)
    top = float(model.config.num_labels - 1)
    out = []
    with torch.no_grad():
        for r in rows:
            enc = tok(r["text"], truncation=True, max_length=max_len, return_offsets_mapping=True)
            tg, mask = token_targets(r, enc["offset_mapping"], smooth=0.0)
            logits = model(input_ids=torch.tensor([enc["input_ids"]], device=dev)).logits[0].float()
            s = (torch.softmax(logits, -1) * levels).sum(-1) / top
            s = s.clamp(1e-6, 1 - 1e-6)
            zl = torch.log(s / (1 - s)).cpu().numpy()
            t = np.array([sum(k * p for k, p in enumerate(v)) / top for v in tg])
            offs = enc["offset_mapping"]
            sents, pos = [], 0
            for piece in SENT.split(r["text"]):
                a = r["text"].find(piece, pos)
                b = a + len(piece)
                pos = b
                idx = [i for i, (x, y) in enumerate(offs) if mask[i] and a <= (x + y) / 2 < b]
                if idx:
                    sents.append(idx)
            out.append({"lang": r["lang"], "label": r["label"], "domain": r["domain"], "z": zl, "t": t, "sents": sents})
    return out


def fit_temperature(z: np.ndarray, t: np.ndarray) -> float:
    best = (1e9, 1.0)
    for T in np.exp(np.linspace(np.log(0.25), np.log(8.0), 60)):
        p = 1 / (1 + np.exp(-z / T))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        nll = -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
        best = min(best, (nll, float(T)))
    return best[1]


def fit_thresholds(
    scores: np.ndarray,
    levels: np.ndarray,
    human_docs: np.ndarray | None = None,
    budget: float = 0.05,
    gen_docs: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Thresholds that keep human text under the false-positive budget, then fit levels.

    This used to maximise level accuracy alone. Nothing in the pipeline knew that the
    product promises at most 5% of human documents flagged at moderate or heavy, so
    nothing was trying to hold it: round 9 scored 0.988 document AUROC in English and
    flagged 6% of human technical prose, failing on the one bar that protects a writer.

    `human_docs` is the document score of each human document in the VALIDATION split,
    never the held-out set. Choosing an operating point against the set the gate is
    measured on would be fitting to the test, which is what the pre-registration forbids;
    choosing it against validation is what calibration is for.

    Among the triples that hold the budget, the one that CATCHES MOST GENERATED
    DOCUMENTS wins, with sentence-level accuracy as the tie-break. It used to be the
    other way around - sentence accuracy decided, and the budget was only a filter - and
    because the budget is easy to hold, sentence accuracy decided alone. It chose
    thresholds far above the bar: round 11 shipped German at moderate 0.900 and flagged
    0.42% of human documents against a 5% budget, paying for that unasked-for headroom
    with 17 points of document recall (69.3% of Claude German caught, against 86.0% at
    the threshold the bar actually allows). Polish and Portuguese each gave away about
    19 points the same way. Sentence marking is a weak feature at 0.610 AUROC on
    co-written text; the document verdict is the product, so the document verdict picks
    the operating point. With no generated documents to measure, the old behaviour
    stands, because then there is nothing better to optimise.
    """
    grid = np.linspace(0.05, 0.95, 37)
    best = ((-1.0, -1.0), (0.15, 0.35, 0.6))
    fallback = (2.0, (0.15, 0.35, 0.6))
    for a, b, c in itertools.combinations(grid, 3):
        pred = (scores >= a).astype(int) + (scores >= b) + (scores >= c)
        acc = np.mean(np.abs(pred - levels) == 0) + 0.5 * np.mean(np.abs(pred - levels) == 1)
        # `moderate` is the one that decides a false positive: the domain table counts a
        # human document flagged when it reaches moderate or heavy.
        flagged = float(np.mean(human_docs >= b)) if human_docs is not None and len(human_docs) else 0.0
        if flagged < fallback[0]:
            fallback = (flagged, (float(a), float(b), float(c)))
        if flagged > budget:
            continue
        # Recall first, sentence accuracy only to break a tie between equal recalls.
        caught = float(np.mean(gen_docs >= b)) if gen_docs is not None and len(gen_docs) else 0.0
        key = (caught, acc)
        if key > best[0]:
            best = (key, (float(a), float(b), float(c)))
    return best[1] if best[0] != (-1.0, -1.0) else fallback[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=4000, help="validation documents in total, split evenly per language")
    ap.add_argument("--langs", default=None, help="comma-separated languages to fit; others fall back to default and report calibrated: false")
    ap.add_argument("--max-human-flagged", type=float, default=0.05,
                    help="share of human validation documents that may reach moderate; the product's own bar")
    ap.add_argument("--features-in-score", action="store_true", help="fuse rule hits into scores (off: rules explain spans only)")
    args = ap.parse_args()

    all_rows = [json.loads(l) for l in (Path(args.data) / "val.jsonl").read_text().splitlines() if l.strip()]
    # Sample per language, so a limit never drops a language that sits late in the file.
    rng = random.Random(0)
    by_lang: dict[str, list] = {}
    for r in all_rows:
        by_lang.setdefault(r["lang"], []).append(r)
    per = max(1, args.limit // max(1, len(by_lang)))
    if args.langs:
        keep = set(args.langs.split(","))
        by_lang = {k: v for k, v in by_lang.items() if k in keep}
        per = max(1, args.limit // max(1, len(by_lang)))
    rows = [r for v in by_lang.values() for r in (v if len(v) <= per else rng.sample(v, per))]
    recs = collect(args.ckpt, rows, args.max_len)
    langs = {}
    report = [f"# Calibration {args.version}", "", f"Fitted on {len(recs)} validation documents.", "",
              "| lang | tokens | T | thresholds | sentence ECE | sentences | human flagged (val) |",
              "|---|---|---|---|---|---|---|"]
    for lang in sorted({r["lang"] for r in recs}):
        rs = [r for r in recs if r["lang"] == lang]
        z = np.concatenate([r["z"] for r in rs])
        t = np.concatenate([r["t"] for r in rs])
        T = fit_temperature(z, t)
        ss, sl, sy = [], [], []
        for r in rs:
            p = 1 / (1 + np.exp(-r["z"] / T))
            for idx in r["sents"]:
                ss.append(p[idx].mean())
                tl = r["t"][idx].mean()
                sl.append(int(round(tl * 3)))
                sy.append(tl)
        ss, sl, sy = np.array(ss), np.array(sl), np.array(sy)
        # The document score of each human validation document, which is what the
        # false-positive budget is counted on.
        human_docs = np.array([
            float((1 / (1 + np.exp(-r["z"] / T))).mean())
            for r in rs
            if r.get("label") == "human"
        ])
        gen_docs = np.array([
            float((1 / (1 + np.exp(-r["z"] / T))).mean())
            for r in rs
            if r.get("label") in ("ai", "polished")
        ])
        th = fit_thresholds(ss, sl, human_docs, args.max_human_flagged, gen_docs)
        held = float(np.mean(human_docs >= th[1])) if len(human_docs) else float("nan")
        e = ece(ss, sy)
        langs[lang] = {
            "calibrated": True,
            "temperature": round(T, 4),
            "model_weight": 1.0,
            "thresholds": {"light": round(th[0], 3), "moderate": round(th[1], 3), "heavy": round(th[2], 3)},
        }
        report.append(
            f"| {lang} | {len(z)} | {T:.3f} | {th[0]:.3f} / {th[1]:.3f} / {th[2]:.3f} | {e:.3f} | {len(ss)} | "
            f"{held:.3f}{'' if held <= args.max_human_flagged else ' OVER'} |"
        )
    default = dict(langs.get("en") or next(iter(langs.values())))
    default["calibrated"] = False
    cal = {
        "version": args.version,
        "note": f"Fitted by calibrate.py on {len(recs)} validation documents from {args.data}. Languages not listed fall back to default, which reports calibrated: false.",
        "fusion": {"worst_decile_bonus": 0.25, "min_words_for_model": 30, "features_in_score": bool(args.features_in_score)},
        "default": default,
        "languages": langs,
    }
    Path(args.out).write_text(json.dumps(cal, indent=2) + "\n")
    Path(args.out).with_suffix(".md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
