#!/usr/bin/env python3
"""Fit the three colours per language on the release binary's grade_score, report held out.

Reads botest-eval --dump files of fixtures/levels/*.jsonl (ids carry kind|grade|half|...).
Colours: human = untouched, touched or lightly edited (<20% of words changed);
polished = 20% or more changed; ai = generated.

Two kinds get cuts. `text`: a whole text's grade_score. `passage`: a run of sentences
scored on its own, as the release binary grades a passage: the fixture's 3-5 sentence
pieces of graded texts, and, with --mixed, the passages the binary drew in
fixtures/levels_mixed (generated runs inside human texts and the reverse), each generated
when at least half its bytes are and human when none are (eval/levels/mixed_passages.py). Per language and kind, two cuts are
fitted on half 0 to maximise balanced accuracy (mean recall over the three colours, so the
fixture's mix does not decide) subject to at most --human-max of the half-0 human rows getting any colour.

Everything printed is half 1, which the fit never saw.

    python eval/levels/fit_colours.py dump1.csv [dump2.csv ...] --write crates/botest-core/calibration/grade-r12.json
"""
import argparse, collections, csv, datetime, itertools, json, os, re
ROOT = os.path.join(os.path.dirname(__file__), "../..")
COLOUR = {"human": 0, "touch": 0, "light": 0, "polish": 1, "rewrite": 1, "ai": 2}
NAMES = ["human", "polished", "ai"]
ap = argparse.ArgumentParser()
ap.add_argument("dumps", nargs="+")
ap.add_argument("--human-max", type=float, default=0.03)
ap.add_argument("--mixed", nargs="*", default=[], help="botest-eval dumps of mixed_passages.py output")
ap.add_argument("--write")
ap.add_argument("--report")
a = ap.parse_args()
rows = collections.defaultdict(list)
provenance = set()
for p in a.dumps:
    lines = open(p).read().splitlines()
    provenance |= {l for l in lines if l.startswith("#")}
    for r in csv.DictReader(l for l in lines if not l.startswith("#")):
        if not r.get("grade_score"):
            continue
        kind, grade, half = r["id"].split("|")[:3]
        rows[(r["lang"], kind)].append((float(r["grade_score"]), grade, int(half)))
truth = {}
for f in os.listdir(os.path.join(ROOT, "fixtures/levels_mixed")) if a.mixed else []:
    for line in open(os.path.join(ROOT, "fixtures/levels_mixed", f)):
        r = json.loads(line)
        truth[r["id"]] = r["ai_spans"]
for p in a.mixed:
    lines = open(p).read().splitlines()
    provenance |= {l for l in lines if l.startswith("#")}
    for r in csv.DictReader(l for l in lines if not l.startswith("#")):
        if not r.get("grade_score"):
            continue
        doc, rng = r["id"].rsplit("#", 1)
        s0, e0 = map(int, rng.split(":"))
        ov = sum(max(0, min(e0, e) - max(s0, s)) for s, e in truth[doc]) / max(1, e0 - s0)
        if 0 < ov < 0.5:
            continue
        rows[(r["lang"], "passage")].append((float(r["grade_score"]), "ai" if ov >= 0.5 else "human", int(doc.split("|")[2])))


def colour(s, c):
    return sum(s >= x for x in c)


def bal(pts, c):
    hit, n = collections.Counter(), collections.Counter()
    for s, g, _ in pts:
        n[COLOUR[g]] += 1
        hit[COLOUR[g]] += colour(s, c) == COLOUR[g]
    return sum(hit[k] / n[k] for k in n) / len(n)


cuts, report = collections.defaultdict(dict), {}
def held_out(L, kind, B, c):
    table = {}
    for g in ("human", "touch", "light", "polish", "rewrite", "ai"):
        ss = [s for s, gg, _ in B if gg == g]
        if ss:
            table[g] = dict(n=len(ss), **{NAMES[k]: round(sum(colour(s, c) == k for s in ss) / len(ss), 3) for k in range(3)})
    pol = [s for s, g, _ in B if g in ("polish", "rewrite")]
    rep = dict(balanced=round(bal(B, c), 3), human_coloured=round(1 - table["human"]["human"], 3),
               polished_caught=round(sum(colour(s, c) >= 1 for s in pol) / max(1, len(pol)), 3),
               ai_red=table.get("ai", {}).get("ai"), by_grade=table)
    report[f"{L}/{kind}"] = rep
    print(f"{L} {kind:7s} right {rep['balanced']:.0%}  human coloured {rep['human_coloured']:.1%} (n={table['human']['n']})  "
          f"polished caught {rep['polished_caught']:.0%}  ai red {rep['ai_red']:.0%}")


for (L, kind), pts in sorted(rows.items()):
    A = [p for p in pts if p[2] == 0]
    B = [p for p in pts if p[2] == 1]
    hum = sorted(s for s, g, _ in A if g == "human")
    floor = hum[min(len(hum) - 1, int(len(hum) * (1 - a.human_max)))]
    vals = sorted(s for s, _, _ in A if s > floor)
    qs = sorted({floor + 1e-6} | {vals[int(len(vals) * q / 80)] for q in range(80)})
    best = max(((bal(A, c), c) for c in itertools.combinations(qs, 2)), key=lambda x: x[0])
    c = best[1]
    cuts[L][kind] = {"polished": round(c[0], 6), "ai": round(c[1], 6)}
    held_out(L, kind, B, c)
if a.write:
    # The core applies these cuts only to the calibration version they were fitted on, so
    # take it from the dumps rather than assume one: every dump must name the same version.
    versions = {re.search(r"calibration=(\S+)", l).group(1) for l in provenance if "calibration=" in l}
    if len(versions) != 1:
        raise SystemExit(f"dumps name {len(versions)} calibration versions ({sorted(versions)}); need exactly one")
    json.dump({
        "for_calibration": versions.pop(),
        "fitted": datetime.date.today().isoformat(),
        "rule": f"two cuts per language and kind on grade_score, maximising balanced accuracy on half 0 of fixtures/levels with at most {a.human_max:.0%} of half-0 human rows coloured; passages scored on their own, from fixtures/levels and fixtures/levels_mixed",
        "source": "fixtures/levels/*.jsonl scored by the release botest-eval --dump; " + "; ".join(sorted(provenance)),
        "held_out": {k: {x: v[x] for x in ("balanced", "human_coloured", "polished_caught", "ai_red")} for k, v in report.items()},
        "grade": {L: {"text": v["text"], "passage": v["passage"]} for L, v in cuts.items() if "text" in v and "passage" in v},
    }, open(a.write, "w"), indent=1)
if a.report:
    json.dump(report, open(a.report, "w"), indent=1)
