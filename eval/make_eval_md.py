# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Assemble the published EVAL.md from one gate run.

    uv run eval/make_eval_md.py --run eval/runs/r12-fp16 \
        --model training/runs/v1/r12/model-fp16 --out EVAL.md

The model repository's card promises a per-language, per-family table "measured on these
exact weights under this exact calibration". This script is what makes that sentence
checkable: it reads the per-language reports a gate run wrote, refuses if any of them
names a different model or a different calibration from the others or from the model
directory, and only then prints the table.

That check is the point of the script, not a precaution around it. Four separate wrong
numbers in this project came from comparing runs as if they were one, and one of them was
found by exactly this test: German had been scored at the start of a run, before the model
directory's descriptor was regenerated, so its report said `mmbert-botest-v1-r12 @
abc32620dd4f` where every later language said `botest-v1-r12 @ 16e00b5ba595`. The weights
on disk had not changed. The report still would have been a table of nine languages with
one of them measured under something else, and no reader could have known.

`--partial` prints what is measured and says plainly which of the model's languages are
missing. Without it, a run short of a language is an error, because a card that says nine
languages above a table of three is the kind of document this project does not publish.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The same operating point, from the same code. A second implementation of "the threshold
# at 5% false positives" is a second chance to handle ties differently, and ties decide
# this: 98.6% of Spanish human documents score exactly 0.000.
from tpr_at_fpr import rate, threshold_for_fpr  # noqa: E402

FPR = 0.05
NAMES = {
    "de": "German", "en": "English", "es": "Spanish", "fr": "French", "it": "Italian",
    "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "tr": "Turkish",
    "ja": "Japanese", "zh": "Chinese", "ru": "Russian", "id": "Indonesian",
}
FAMILIES = {"gpt": "GPT", "claude": "Claude", "grok": "Grok", "gemini": "Gemini", "mistral": "Mistral"}


def toml_str(body: str, key: str) -> str:
    m = re.search(rf'^{key} *= *"([^"]*)"', body, re.M)
    return m.group(1) if m else ""


def toml_list(body: str, key: str) -> list[str]:
    m = re.search(rf"^{key} *= *\[([^\]]*)\]", body, re.M)
    return [x.strip().strip('"') for x in m.group(1).split(",") if x.strip()] if m else []


def sections(md: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    cur = ""
    for line in md.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        elif cur:
            out[cur].append(line)
    return out


def rows_of(sec: list[str], lang: str) -> list[list[str]]:
    """Table rows belonging to one language, as cell lists."""
    out = []
    for line in sec:
        if line.startswith(f"| {lang} ") or line.startswith(f"| {lang} |"):
            out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out


def dump_identity(path: Path) -> tuple[str, str] | None:
    """The model and calibration a dump names, from its own first line.

    Dumps written before the scorer recorded this have no such line; the caller decides
    whether an unverifiable dump may be published, and for the family table it may not.
    """
    with path.open() as f:
        first = f.readline()
    if not first.startswith("#"):
        return None
    # The model name carries its revision after a space ("name @ abc123"), so it is read
    # up to the next key rather than as one word.
    m = re.search(r"model=(.+?)\s+calibration=(\S+)", first)
    return (m.group(1).strip(), m.group(2).strip()) if m else None


def report_identity(path: Path) -> tuple[str, str] | None:
    """The same pair, from a report rather than a dump."""
    if not path.is_file():
        return None
    body = path.read_text()
    m = re.search(r"^- model: (.+)$", body, re.M)
    c = re.search(r"^- calibration: (.+)$", body, re.M)
    return (m.group(1).strip(), c.group(1).strip()) if m and c else None


def dump_rows(path: Path) -> list[dict]:
    with path.open() as f:
        out = []
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if not r.get("score"):
                continue
            r["score"] = float(r["score"])
            out.append(r)
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, help="a gate run directory, e.g. eval/runs/r12-fp16")
    ap.add_argument("--model", required=True, type=Path, help="the model directory that run measured")
    ap.add_argument("--out", type=Path, help="write here instead of stdout")
    ap.add_argument("--partial", action="store_true", help="allow languages to be missing, and say which")
    args = ap.parse_args()

    toml = (args.model / "model.toml").read_text()
    name = toml_str(toml, "name")
    revision = toml_str(toml, "revision")
    cal_version = toml_str(toml, "calibration_version")
    langs = toml_list(toml, "languages")
    if not langs:
        print(f"no languages in {args.model}/model.toml", file=sys.stderr)
        return 1

    reports: dict[str, dict[str, list[str]]] = {}
    declared: dict[str, tuple[str, str]] = {}
    missing = []
    for lang in langs:
        md = args.run / f"{lang}.md"
        if not md.is_file() or not md.stat().st_size:
            missing.append(lang)
            continue
        body = md.read_text()
        m = re.search(r"^- model: (.+)$", body, re.M)
        c = re.search(r"^- calibration: (.+)$", body, re.M)
        if not m or not c:
            print(f"{md} has no model or calibration line; it is not a gate report", file=sys.stderr)
            return 1
        declared[lang] = (m.group(1).strip(), c.group(1).strip())
        reports[lang] = sections(body)

    if missing and not args.partial:
        print(
            f"{args.run} has no report for: {', '.join(missing)}. The model claims "
            f"{len(langs)} languages and a table of {len(reports)} under a card that says "
            f"{len(langs)} is a document this project does not publish. Finish the run, or "
            "pass --partial and the missing languages will be named in the output.",
            file=sys.stderr,
        )
        return 1

    # Every report must agree, with each other and with the model directory.
    ids = set(declared.values())
    if len(ids) > 1:
        print("these reports were not all produced by the same model and calibration:", file=sys.stderr)
        for lang, (mo, ca) in sorted(declared.items()):
            print(f"  {lang}: model {mo}, calibration {ca}", file=sys.stderr)
        print(
            "Re-measure the odd ones out. A combined table is one measurement or it is "
            "nothing, and the difference does not show up in any cell.",
            file=sys.stderr,
        )
        return 1
    if not ids:
        print(f"no reports at all in {args.run}", file=sys.stderr)
        return 1
    rep_model, rep_cal = next(iter(ids))
    short = revision[:12]
    if name and not rep_model.startswith(name):
        print(
            f"the reports were produced by {rep_model}, but {args.model}/model.toml names "
            f"{name}. The run measured a different model from the one being published.",
            file=sys.stderr,
        )
        return 1
    if short and short not in rep_model:
        print(
            f"the reports were produced by {rep_model}, but the manifest pins revision "
            f"{short}. These are not the published weights.",
            file=sys.stderr,
        )
        return 1
    if cal_version and not rep_cal.startswith(cal_version):
        print(
            f"the reports used calibration {rep_cal}, the manifest names {cal_version}.",
            file=sys.stderr,
        )
        return 1

    o: list[str] = []
    w = o.append
    w(f"# What {name} was measured on\n")
    w(
        f"Generated by `eval/make_eval_md.py` from one run of `eval/gates_langs.sh`. Every "
        f"number below comes from that run, on these weights (`{rep_model}`) under this "
        f"calibration (`{rep_cal}`), and the script refuses to print a table whose languages "
        "were not all measured by the same pair.\n"
    )
    w("```sh")
    w(f"eval/gates_langs.sh <model dir> <out dir>      # the per-language tables")
    w(f"eval/gates_families.sh <model dir> <out dir>   # the per-family table")
    w(f"uv run eval/make_eval_md.py --run <out dir> --model <model dir> --out EVAL.md")
    w("```\n")
    if missing:
        w(
            "**This table is incomplete.** No measurement is published here for "
            + ", ".join(NAMES.get(m, m) for m in missing)
            + ". Those languages are calibrated and the tool will score them; their numbers "
            "are simply not in this file yet.\n"
        )

    done = [l for l in langs if l in reports]

    # A language the scorer judges has to be a language that passed its gate. The two
    # facts come from two different files on purpose - the verdict from the gate report,
    # the judged list from the calibration the scorer reads at run time - and the only
    # reason to read both is that they can disagree. They have before: a language that
    # missed its bar kept its `calibrated` flag and carried on handing out levels, which
    # is why eval/apply_gates.py exists. Publishing a document whose own gate table says
    # NOT SUPPORTED beside a sentence promising that language is scored would put the
    # contradiction in writing, under a card that says these are the measured numbers.
    cal_now = json.loads((args.model / "calibration.json").read_text())
    judged_now = {k for k, v in cal_now.get("languages", {}).items() if v.get("calibrated")}
    verdicts: dict[str, str] = {}
    for lang in done:
        for r in rows_of(reports[lang].get("Gates", []), lang):
            if len(r) >= 7:
                verdicts[lang] = r[6].strip()
    judged_but_failing = sorted(
        (l, v) for l, v in verdicts.items() if v.lower() != "supported" and l in judged_now
    )
    if judged_but_failing:
        for l, v in judged_but_failing:
            row = next(
                (r for r in rows_of(reports[l].get("Gates", []), l) if len(r) >= 7), None
            )
            print(
                f"{l}: the gate report says {v}, but {args.model}/calibration.json marks "
                f"it calibrated, so the shipped scorer judges it.",
                file=sys.stderr,
            )
            if row:
                print(f"    {' | '.join(row[1:7])}", file=sys.stderr)
        print(
            "Either the language passes and is judged, or it fails and is refused by "
            "name. Run eval/apply_gates.py against this run to set the flags from the "
            "verdicts, or fix the calibration and re-measure. A published table that "
            "says NOT SUPPORTED next to a promise that the language is scored is the "
            "one document this project does not get to ship.",
            file=sys.stderr,
        )
        return 1
    passing_but_refused = sorted(
        l for l, v in verdicts.items() if v.lower() == "supported" and l not in judged_now
    )
    if passing_but_refused:
        print(
            "these languages pass every gate but are not marked calibrated, so the tool "
            f"refuses them: {', '.join(passing_but_refused)}. That is safe but unclaimed.",
            file=sys.stderr,
        )

    w("## Gates\n")
    w(
        "A language ships as supported only if it passes every gate on its own frozen "
        "held-out set, and the bars were pre-registered before the round ran. The document "
        "AUROC bar decides it, on the point estimate.\n"
    )
    w("| language | doc AUROC (>= 0.93) | TPR at 5% FPR | worst dated domain FP (<= 5%) | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |")
    w("|---|---|---|---|---|---|---|")
    for lang in done:
        for r in rows_of(reports[lang].get("Gates", []), lang):
            if len(r) >= 7:
                w("| " + " | ".join([NAMES.get(lang, lang)] + r[1:7]) + " |")
    w("")

    w("## Document-level scores\n")
    w(
        "`TPR at 5% FPR` takes its threshold from this language's own human held-out "
        "documents, so it says what share of generated text is caught when one human "
        "document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; the "
        "sets differ in size by more than a factor of two.\n"
    )
    w("| language | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |")
    w("|---|---|---|---|---|---|---|")
    for lang in done:
        for r in rows_of(reports[lang].get("Document-level scores", []), lang):
            if len(r) >= 7:
                w("| " + " | ".join([NAMES.get(lang, lang)] + r[1:7]) + " |")
    w("")

    # Per-family catch rates, if the family run has been done.
    fam_dir = args.run / "fam"
    fam_rows: list[tuple[str, str, int, float, float]] = []
    for lang in done:
        gate_dump = args.run / f"{lang}.csv"
        if not gate_dump.is_file():
            continue
        # This dump supplies the threshold every family row for this language is measured
        # against. Its report has already been checked; where the dump itself says who
        # made it, the two must agree, because a dump re-run without its report is the
        # one way they can come apart.
        own = dump_identity(gate_dump)
        if own is not None and own != (rep_model, rep_cal):
            print(
                f"{gate_dump} was produced by model {own[0]} calibration {own[1]}, but "
                f"{args.run / f'{lang}.md'} reports {rep_model} / {rep_cal}. The dump and "
                "the report beside it are two different measurements.",
                file=sys.stderr,
            )
            return 1
        human = [r["score"] for r in dump_rows(gate_dump) if r["label"] == "human"]
        t = threshold_for_fpr(human, FPR)
        for fam in FAMILIES:
            p = fam_dir / f"{fam}_{lang}.csv"
            if not p.is_file():
                continue
            # The family table borrows this language's threshold, so a family dump
            # measured under another model would be compared against a number that was
            # never its own. The dump says who made it; where it does not, the report the
            # same invocation wrote beside it does.
            got = dump_identity(p) or report_identity(p.with_suffix(".md"))
            if got is None:
                print(
                    f"{p} does not name the model that produced it, and neither does "
                    f"{p.with_suffix('.md')}. Re-run eval/gates_families.sh with a "
                    "current botest-eval; an unattributable dump is not publishable.",
                    file=sys.stderr,
                )
                return 1
            if got != (rep_model, rep_cal):
                print(
                    f"{p} was produced by model {got[0]} calibration {got[1]}, but the "
                    f"per-language reports were produced by {rep_model} / {rep_cal}. "
                    "The family rows and the threshold they borrow must come from one "
                    "measurement.",
                    file=sys.stderr,
                )
                return 1
            gen = [r["score"] for r in dump_rows(p) if r["label"] != "human"]
            if gen:
                fam_rows.append((lang, fam, len(gen), rate(gen, t), t))
    if fam_rows:
        w("## By generator family\n")
        w(
            "The share of each family's generated documents the tool catches, at the "
            "threshold this language's clean human held-out set puts at 5% false positives "
            "— the same threshold as the table above. These family sets hold generated "
            "documents only, so they cannot carry their own operating point; borrowing the "
            "language's own is sound and is stated here rather than left for a reader to "
            "assume. A family with no documents for a language is absent from the table, "
            "not reported as zero.\n"
        )
        w("| language | family | documents | caught at 5% FPR | threshold |")
        w("|---|---|---|---|---|")
        for lang, fam, n, caught, t in fam_rows:
            w(f"| {NAMES.get(lang, lang)} | {FAMILIES[fam]} | {n} | {caught:.3f} | {t:.6f} |")
        w("")
        w(
            "The open-weight families (16 models) are inside the per-language sets above "
            "rather than broken out here; `training/runs/v1/*/heldout/DATA.md` lists them.\n"
        )

    w("## False positives, by domain\n")
    w(
        "The share of human documents the tool puts at moderate or heavy, per domain and "
        "never averaged: an average hides the one register that misbehaves.\n"
    )
    w("| language | domain | human documents | moderate or heavy |")
    w("|---|---|---|---|")
    for lang in done:
        for r in rows_of(reports[lang].get("Documents at moderate or heavy, by domain", []), lang):
            if len(r) >= 5 and r[1] == "human":
                w(f"| {NAMES.get(lang, lang)} | {r[2]} | {r[3]} | {r[4]} |")
    w("")

    w("## Human text a model rewrote\n")
    w(
        "Human documents put through a model, scored at the same threshold. These rows are "
        "part of no gate: rewritten human text is a different question from generated text, "
        "and the right answer for a sentence a person wrote and a model polished is not "
        "obvious even to the person.\n"
    )
    w("| language | documents | caught at 5% FPR |")
    w("|---|---|---|")
    for lang in done:
        for r in rows_of(reports[lang].get("Polished human text", []), lang):
            if len(r) >= 3:
                w(f"| {NAMES.get(lang, lang)} | {r[1]} | {r[2]} |")
    w("")

    w("## Provenance changes inside one document\n")
    w(
        "Spliced documents: a generated run inside human text, or the reverse. Sentence "
        "AUROC here is what decides whether the tool may mark passages at all; the document "
        "score says nothing about it.\n"
    )
    w("| language | localisation AUROC (> 0.85) | sentences (generated / human) |")
    w("|---|---|---|")
    for lang in done:
        for r in rows_of(reports[lang].get("Localisation", []), lang):
            if len(r) == 3 and "AUROC" not in r[1] and ("pass" in r[1] or "fail" in r[1]):
                w(f"| {NAMES.get(lang, lang)} | {r[1]} | {r[2]} |")
    w("")

    # Which languages are judged is read from the calibration the model ships with, not
    # from a list written here: a language cannot be scored and documented as refused at
    # the same time if the document and the scorer read the same file.
    cal = json.loads((args.model / "calibration.json").read_text())
    judged = sorted(k for k, v in cal.get("languages", {}).items() if v.get("calibrated"))
    uncal = sorted(k for k, v in cal.get("languages", {}).items() if not v.get("calibrated"))
    w("## Which languages are judged\n")
    w(
        "These, and only these: "
        + ", ".join(NAMES.get(l, l) for l in judged)
        + ". The list is the set of languages `calibration.json` marks `calibrated`, which "
        "is the same file the scorer reads at run time, so this document cannot claim a "
        "language is refused while the tool scores it. Everything else is refused by name "
        "rather than given a number nobody fitted a threshold for"
        + (
            ", including "
            + ", ".join(NAMES.get(l, l) for l in uncal)
            + (", which is " if len(uncal) == 1 else ", which are ")
            + "in the calibration file but not marked calibrated"
            if uncal
            else ""
        )
        + ".\n"
    )

    w(
        "One thing matters more than any cell above: every generated document in these sets "
        "is a model answering our prompt. A model doing a real person's specific errand, in "
        "their words, with their constraints, is a harder case than any of them.\n"
    )

    body = "\n".join(o)
    if args.out:
        args.out.write_text(body)
        print(f"wrote {args.out}: {len(done)} languages, {len(fam_rows)} family rows", file=sys.stderr)
        if missing:
            print(f"missing: {', '.join(missing)}", file=sys.stderr)
    else:
        print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
