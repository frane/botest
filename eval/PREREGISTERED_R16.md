# Round 16, pre-registered: English formulaic human text

Written 2026-11-20, before any data is built or any job is launched.

## Why

The three-colour grade (CHANGELOG, `eval/levels/`) catches polished English text 27% of
the time against 44-69% elsewhere. The cause is measured: on held-out English human text,
12% of template student essays (`essay_template`, ivypanda) and 5% of arXiv abstracts
(`technical`) score as fully generated, against 0-1% of forum posts. Those human texts sit
at the top of the score range, so the English cuts sit there too, and polished text below
them cannot be coloured. The round 12 training split holds no English `essay_template` or
`technical` human rows at all: the model has never been shown this register as human.

## Change

Round 12's recipe and data (joint12, mmBERT-small, 2 epochs, batch 32, max length 512),
plus English human rows from the two registers, drawn from groups that appear in no
held-out, validation or test split (checked by group id before staging, as for round 15):

* 3,000 arXiv abstracts up to 2021 (`arxiv_2021`): human by date.
* 3,000 template student essays (`essay_mill`). Provenance unverified: the dump was
  uploaded in January 2023 and has no per-row dates, so some rows may be generated. They
  are labelled human anyway; bar 2 reports the two registers apart so that a gain carried
  only by essays is visible.

Nothing else changes. The held-out English rows of these two registers stop being an
unseen domain; they remain unseen texts and groups.

## Bars (all on held-out halves the fit never saw, same scripts as the grade)

1. English whole texts (`eval/levels/text_check.py`, after the floor): polished caught at
   least 40% (now 27%) with human or lightly edited coloured at most 5.7% (now 5.7%).
2. English held-out human texts scoring above 2.0 of 3 on grade_score (where 12% and 5% were measured): essays
   at most 6% (now 12%), abstracts at most 2.5% (now 5%), forum not above 1%. Reported per
   register.
3. No regression elsewhere: in each other language, whole-text right (balanced) within 2
   points of round 12 and generated red within 3 points; mixed-text passage separation
   (`eval/levels/mixed_check.py` / AUROC as in the CHANGELOG) at least 0.88 (now 0.90).
4. Document detection: English and multilingual TPR at the shipped FPR within 1 point of
   round 12 on the existing held-out gates.

Round 16 replaces round 12 only if all four hold. Otherwise round 12 keeps shipping and
this file records the result.

## Cost

English human is already the largest balanced cell (64,835 rows; 52 cells). Adding 6,000
makes it 70,835, the same top cell as round 15: 230,214 optimiser steps, measured on round
15 at about 9.1 hours on `a100-large` ($2.50/h), about $23. `train.py --max-hours 9.3`
saves before the 10-hour job timeout: hard ceiling $25. Recalibration and the evaluations
run locally at no cost.

## Run

Approved by the owner on 2026-11-20 ("go", ceiling $25). Corpus built by
`hf_jobs/make_joint16.py` (6,000 rows added, 1,903 candidate groups dropped as held out,
0 added rows matching any held-out, calibration, validation, test or fixture text),
230,213 optimiser steps. Job 6b00acb84fdc5ab3c55be226 on `a100-large`.

    uv run python hf_jobs/make_joint16.py --joint12 runs/v1/lang/joint12 --out runs/v1/lang/joint16
    BOTEST_DATA=runs/v1/lang/joint16 BOTEST_UPLOAD_DATA=1 \
      BOTEST_TRAIN_ARGS="--epochs 2 --batch 32 --max-len 512 --max-hours 9.3" \
      hf_jobs/launch_round.sh r16 a100-large

## Round 12 baselines

Measured after the bars above were written and the job was launched, on the half-1 rows the
bars are judged on (`eval/levels/text_check.py`, the binary at commit a13ad9f):

* Bar 1, English whole texts: polished caught 27%, human or lightly edited coloured 5.7%.
* Bar 2, English human above 2.0: essays 12.5% (n=96), abstracts 7.2% (n=97), forum 0.0%
  (n=93). The bar's "now" figures (12%, 5%) were taken over both halves; on half 1 alone
  abstracts start higher, so the 2.5% bar is harder than it read. The bars stand as written.
* Bar 3, whole texts right / generated red: de 75/86, es 76/91, fr 77/84, it 71/85,
  nl 74/76, pl 75/76, pt 73/84, tr 74/85; passage separation on mixed texts 0.90.
* Bar 4: the shipped round 12 gates (`eval/HELDOUT.md`).

## Result

Measured 2026-11-21 on round 16 stored at float16 (`training/to_fp16.py`), scored at f32
with its own job calibration (`v1-r16`) by the binary on branch `grade-colours`. Colour cuts
refitted for round 16 by `eval/levels/fit_colours.py` on half 0, exactly as for round 12, and
read through `--cuts` by `text_check.py`; every figure is half 1.

    botest-eval --model-dir <r16 fp16> --calibration <r16 fp16>/calibration.json \
        --data fixtures/levels{,_mixed}/<L>.jsonl --dump ...
    eval/levels/mixed_passages.py --out mxp mx/*.csv   # then botest-eval on mxp/*.jsonl
    eval/levels/fit_colours.py lv/*.csv --mixed mxp/*.csv --write grade-r16.json
    eval/levels/text_check.py --cuts grade-r16.json --levels lv/*.csv --mixed mx/*.csv

**Bar 1 - missed.** English whole texts after the floor: polished caught 70% (bar 40%, round
12 27%), but human or lightly edited coloured 7.9% (bar 5.7%). Before the floor 68% / 5.9%.

**Bar 2 - held.** English held-out human above 2.0: essays 2.1% (n=96, bar 6%, round 12
12.5%), abstracts 1.0% (n=97, bar 2.5%, round 12 7.2%), forum 0.0% (n=93).

**Bar 3 - missed, twice.** Whole texts right / generated red, round 16 against round 12:
de 78/86 (75/86), es 78/91 (76/91), fr 77/89 (77/84), it 72/82 (71/85), **nl 73/72
(74/76: red down 4, bar 3)**, pl 77/80 (75/76), pt 74/85 (73/84), tr 78/85 (74/85).
**Mixed-text passage separation 0.873** (bar 0.88; round 12 0.897 on the same passages
scored standalone, both halves; half 1 0.872 against 0.897). Lower in every language:
de 0.901 (0.905), en 0.940 (0.945), es 0.866 (0.897), fr 0.869 (0.917), it 0.867 (0.922),
nl 0.856 (0.892), pl 0.882 (0.909), pt 0.893 (0.922), tr 0.839 (0.890). Not a bar, but seen:
German human or lightly edited texts coloured 6.8% against 2.4%.

**Bar 4 - mixed, and Dutch drops out.** `eval/gates_langs.sh` on round 16 (`eval/runs/r16-fp16`)
against round 12 (`eval/runs/r12-fp16`), TPR at a 1% / 5% human false-positive rate taken from
the dumps, round 16 (round 12): en 0.955/0.978 (0.662/0.968); de 0.867/0.909 (0.865/0.903);
es 0.897/0.930 (0.901/0.926); fr 0.881/0.903 (0.876/0.925); it 0.843/0.906 (0.865/0.920);
nl 0.805/0.843 (0.794/0.851); pl 0.862/0.893 (0.837/0.904); pt 0.866/0.886 (0.863/0.900);
tr 0.843/0.888 (0.829/0.899). The eight others pooled 0.856/0.894 (0.854/0.895). English
gains 29 points at 1%; pooled multilingual holds; French and Italian lose more than a point
at one rate each. Document AUROC falls in every language but German and English (fr 0.983
to 0.954, it 0.982 to 0.956, nl 0.952 to **0.929, under the 0.93 gate: Dutch would ship as
not supported**).

Round 16 does not replace round 12. Adding English human text from the two registers did what
it was for - the English human tail fell from 12.5% and 7.2% to 2.1% and 1.0% - but it cost
passage separation in every language and did not bring English human colouring under the bar.

After the result, not pre-registered: the colour cuts' human allowance is a setting, not part
of the model. Refitted with `fit_colours.py --human-max 0.02`, English whole texts read human
coloured 3.8% with polished caught 61% (round 12 shipped: 5.7% / 27%); German at that setting
5.9% (round 12 2.4%). Choosing it after seeing the numbers is a post-hoc decision and would
have to be reported as one.

Also after the result (`eval/gates_families.sh`, catch rate at each language's 5% threshold,
round 12 to round 16, 979 documents in 19 family-language sets): all families 90.7% to 91.1%.
Grok gains (en 71 to 86, it 63 to 78, es 81 to 86, pl 80 to 84, pt 80 to 77); GPT loses
outside English (de 99 to 96, es 96 to 93, fr 98 to 92); English frontier is flat or up
(claude 93 to 96, gpt 96, gemini 95). Sets are small (11-100 documents).
