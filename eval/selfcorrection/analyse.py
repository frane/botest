# /// script
# requires-python = ">=3.11"
# dependencies = ["scikit-learn>=1.5", "numpy>=1.26", "scipy>=1.11"]
# ///
"""T3 analysis: the pre-registered bars, judged by the frozen detectors.

Thresholds for each detector are set per domain at 5% FPR on the human references of
that domain, then TPR is read off for every arm. Our own score is printed for
reference and decides nothing. P1 (does the detector add value) is the A3 against A2
contrast on both independent detectors, with McNemar for significance and a Goodhart
check against the style detector. P4 is the multi-sample style AUROC at n=10.

    uv run eval/selfcorrection/analyse.py
"""

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
ARMS = ("A0", "A1", "A2", "A3")
TRACKS = ("frontier", "open")


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    a = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i = 0.0, 0
    while i < len(a):
        j = i
        while j < len(a) and a[j][0] == a[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank += sum(1 for k in range(i, j) if a[k][1]) * avg
        i = j
    n_p, n_n = len(pos), len(neg)
    return (rank - n_p * (n_p + 1) / 2) / (n_p * n_n)


def threshold_at_fpr(human: list[float], fpr: float, higher_is_machine: bool) -> float:
    """Value that flags `fpr` of human texts."""
    xs = sorted(human, reverse=higher_is_machine)
    k = max(0, min(len(xs) - 1, int(fpr * len(xs)) - 1))
    return xs[k]


def tpr(vals: list[float], thr: float, higher_is_machine: bool) -> tuple[float, list[bool]]:
    flags = [(v >= thr) if higher_is_machine else (v <= thr) for v in vals if not math.isnan(v)]
    return (sum(flags) / max(1, len(flags))), flags


def mcnemar(a: list[bool], b: list[bool]) -> float | None:
    """Two-sided exact McNemar on paired flags."""
    n = min(len(a), len(b))
    b01 = sum(1 for i in range(n) if a[i] and not b[i])
    b10 = sum(1 for i in range(n) if b[i] and not a[i])
    if b01 + b10 == 0:
        return None
    return float(stats.binomtest(b01, b01 + b10, 0.5).pvalue)


def multisample_auroc(machine: list[float], human: list[float], n: int, draws: int = 400, seed: int = 3) -> float | None:
    if len(machine) < n or len(human) < n:
        return None
    rng = np.random.default_rng(seed)
    m = [float(np.mean(rng.choice(machine, n, replace=False))) for _ in range(draws)]
    h = [float(np.mean(rng.choice(human, n, replace=False))) for _ in range(draws)]
    return auroc(m, h)


def main() -> None:
    out_lines = []
    for domain in ("d1", "d2"):
        tasks = {r["id"]: r for r in rows(HERE / f"tasks_{domain}.jsonl")}
        human_ids = [t for t in tasks.values() if t["split"] == "test"]
        scores = {}  # (track, arm) -> {id: {detector: value}}
        for key, path in [("human", HERE / f"scored_human_{domain}.jsonl")] + [
            ((t, a), HERE / f"scored_{domain}_{a}_{t}.jsonl") for t in TRACKS for a in ARMS
        ]:
            scores[key] = {r["id"]: r for r in rows(path)}
        if not scores["human"]:
            print(f"{domain}: no detector scores yet, run score_all.sh first")
            continue
        for det, higher in (("style_logit", True), ("binoculars", False)):
            hv = [r[det] for r in scores["human"].values() if det in r and not math.isnan(r[det])]
            if not hv:
                continue
            thr = threshold_at_fpr(hv, 0.05, higher)
            out_lines.append(f"\n### {domain}, {det} (threshold {thr:.3f} at 5% FPR on {len(hv)} human texts)\n")
            out_lines.append("| track | arm | n | TPR@5%FPR | AUROC vs human | our score (mean) |")
            out_lines.append("|---|---|---|---|---|---|")
            flags_by = {}
            for track in TRACKS:
                for arm in ARMS:
                    rs = scores.get((track, arm)) or {}
                    vals = [r[det] for r in rs.values() if det in r and not math.isnan(r[det])]
                    if not vals:
                        continue
                    t, flags = tpr(vals, thr, higher)
                    flags_by[(track, arm)] = flags
                    ours = [r.get("our_score") for r in rs.values() if r.get("our_score") is not None]
                    a = auroc(vals, hv) if higher else auroc([-v for v in vals], [-v for v in hv])
                    out_lines.append(
                        f"| {track} | {arm} | {len(vals)} | {t:.3f} | {a:.3f} | {np.mean(ours):.3f} |"
                        if a is not None else f"| {track} | {arm} | {len(vals)} | {t:.3f} | n/a | {np.mean(ours):.3f} |"
                    )
            for track in TRACKS:
                if (track, "A2") in flags_by and (track, "A3") in flags_by:
                    t2 = sum(flags_by[(track, "A2")]) / len(flags_by[(track, "A2")])
                    t3 = sum(flags_by[(track, "A3")]) / len(flags_by[(track, "A3")])
                    p = mcnemar(flags_by[(track, "A2")], flags_by[(track, "A3")])
                    out_lines.append(
                        f"\nP1 contrast, {track}: A2 {t2:.3f} -> A3 {t3:.3f}, drop {100 * (t2 - t3):.1f} pp, "
                        f"McNemar p {'n/a' if p is None else f'{p:.4f}'} (bar: drop >= 15 pp and p < 0.05)"
                    )
        # P4: multi-sample style AUROC
        hv = [r["style_logit"] for r in scores["human"].values() if "style_logit" in r]
        out_lines.append("\n| track | arm | style AUROC n=1 | n=5 | n=10 (bar <= 0.90) |")
        out_lines.append("|---|---|---|---|---|")
        for track in TRACKS:
            for arm in ARMS:
                rs = scores.get((track, arm)) or {}
                vals = [r["style_logit"] for r in rs.values() if "style_logit" in r]
                if not vals:
                    continue
                a1, a5, a10 = (multisample_auroc(vals, hv, n) for n in (1, 5, 10))
                fmt = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
                out_lines.append(f"| {track} | {arm} | {fmt(a1)} | {fmt(a5)} | {fmt(a10)} |")
    print("\n".join(out_lines))


if __name__ == "__main__":
    main()
