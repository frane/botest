# Round 17, pre-registered: English formulaic text without the cost elsewhere

Written 2026-11-23, before any data is built or any job is launched.

## Why

Round 16 (`eval/PREREGISTERED_R16.md`) added 6,000 English human rows from two registers.
English improved sharply: held-out human essays and abstracts scoring above 2.0 fell from
12.5% / 7.2% to 2.1% / 1.0%, and generated English caught at 1% false positives rose from
66% to 96%. Everything else got slightly worse. Passage separation on mixed texts fell from
0.897 to 0.873 in every language, and document AUROC fell 1.5-3 points outside English and
German. Dutch reads 0.929 against the 0.93 support gate (95% interval 0.911-0.948).

Two readings of that cost, both measured:

* **Register as a shortcut.** The 3,000 essays came with no generated essays at all, so the
  model could learn that this formal register is human. Generated Dutch texts scoring below
  the human median rose from 12 to 20 of 369, concentrated in expository and web text.
* **Padding.** `train.py` pads every (language, label) cell up to the largest. English human
  was already the largest (64,835) and became 70,835, so every other cell was repeated about
  9% more, the smallest (590 rows) about 120 times.

## Change

Round 16's corpus, with two changes:

1. **Generated counterparts for the essays.** 3,000 generated English essays, each mirroring
   one human essay's topic and length (`gen.py --mode mirror`), labelled ai, domain
   `essay_template`. **Half come from frontier models** on the local subscriptions: 1,500
   split evenly between `claude:sonnet`, `codex:gpt-5.6-terra` and
   `agy:gemini-3.8-flash-high`, 450 a day over four days (`runs/v1/gen/r17_frontier.sh`,
   ceiling set by the owner 2026-11-23). The other 1,500 come from the twelve open models
   in `configs/hf_models.txt`. Open models alone would risk teaching that open-model essays
   are generated and well-written formal essays are human. That is the frontier text people
   actually paste, and 94% of the generated English already in training is older or open.
   The arXiv abstracts already have 3,577 generated abstracts in the corpus.
2. **The top cell back to round 12's size.** 6,000 English human rows removed, 3,000 each
   from `forum` (18,890) and `legal` (18,693). These are the two largest English human
   registers, and their held-out rates are 0-1%. Drawn at random with seed 17, so English
   human is 64,835 again and no other cell is repeated more than in round 12.

Same recipe otherwise: mmBERT-small, 2 epochs, batch 32, max length 512. The same exclusion
against every held-out, calibration, validation, test and fixture text as
`hf_jobs/make_joint16.py`.

## Bars (held-out halves the fit never saw, same scripts as round 16)

1. English whole texts (`eval/levels/text_check.py`, after the floor): polished caught at
   least 40% with human or lightly edited coloured at most 5.7%. Colour cuts fitted with
   `fit_colours.py` at the default 3% allowance. The 2% allowance is fixed here, in advance,
   as the second reading for English only; the bar holds if either reading meets it.
2. English held-out human above 2.0: essays at most 6%, abstracts at most 2.5%, forum not
   above 1%.
3. No regression elsewhere against round 12. In each other language, whole-text right
   within 2 points and generated red within 3. Mixed-text passage separation at least 0.88.
4. Document detection: every language passes its `eval/gates_langs.sh` gates (Dutch
   included, AUROC at least 0.93). English and the other eight pooled: TPR at 1% and 5%
   false positives no more than 1 point below round 12.

5. Frontier families (`eval/gates_families.sh`, catch rate at each language's 5%
   false-positive threshold): no family-language set more than 2 points below round 12.
   Round 16 is reported on the same table for reference.

Round 17 replaces round 12 if all five hold. If bars 2, 4 and 5 hold and 1 or 3 misses by
little, the result goes to the owner as a trade with the numbers, as round 16 did. No
automatic decision either way.

## Cost

* Generation: open half $0.63 estimated by `gen.py` at listed prices, cap $3. Frontier half
  on the subscriptions: 1,500 calls, no dollar cost, about four days.
* Training: top cell 64,835 across 52 cells, 210,713 optimiser steps, about 8.0 hours on
  `a100-large` ($2.50/h) at round 16's measured 7.3 steps/s, about $20.
  `--max-hours 8.8` saves before the 10-hour timeout.
* Hard ceiling for the round: $25.

## Run

Approved by the owner on 2026-11-23 ("go"). Generation started 2026-11-23 11:00; training
starts after the last frontier batch.

Gemini's subscription quota ran out during the first batch (63 Gemini essays kept). Batches
2-4 use Claude and Codex only, 150 calls a day each (`runs/v1/gen/r17_frontier2.sh`), so the
frontier half ends at about 1,100 essays rather than 1,500. The owner accepted that on
2026-11-23 ("gemini is fine"). Open half: 1,413 kept of 1,500, $1.09.

## Result

Measured 2026-11-26/27 on round 17 stored at float16 (`training/to_fp16.py`), scored at f32
with its own job calibration (`v1-r17`) by the binary on branch `grade-colours`, the same
commands as round 16. Colour cuts refitted for round 17 on half 0 (`fit_colours.py`, now
`crates/botest-core/calibration/grade-r17.json`); every figure is half 1. Training: 210,713
steps, 8.1 h on a100-large, about $21.

**Bar 1 - held.** English whole texts after the floor: human or lightly edited coloured 5.7%
(bar 5.7%), polished caught 65% (bar 40%; round 12 5.7% / 27%, round 16 7.9% / 70%). At the
pre-fixed 2% reading: 2.6% / 49%.

**Bar 2 - held.** English held-out human above 2.0: essays 2.1% (n=96), abstracts 1.0%
(n=97), forum 0.0% (n=93); the same as round 16.

**Bar 3 - missed on whole texts in three languages; passages held.** Whole texts right /
generated red, round 17 against round 12: de 78/88 (75/86), es 76/92 (76/91), **fr 72/84
(77/84)**, it 76/87 (71/85), nl 76/74 (74/76), **pl 71/79 (75/76)**, **pt 69/84 (73/84)**,
tr 76/86 (74/85). French, Polish and Portuguese are 4-5 points down on right (bar 2); French
and Polish colour more human or lightly edited texts (8.7% against 6.9%, 5.6% against 2.8%),
Portuguese catches fewer polished (49% against 55%). Mixed-text passage separation 0.896 (bar
0.88; round 12 0.897, round 16 0.873); half 1 0.894. de 0.906, en 0.945, es 0.897, fr 0.911,
it 0.923, nl 0.880, pl 0.903, pt 0.917, tr 0.892.

**Bar 4 - held.** Every language passes `eval/gates_langs.sh` (`eval/runs/r17-fp16`); Dutch
document AUROC 0.942 (round 16 0.929, round 12 0.952). TPR at 1% / 5% false positives, round
17 (round 12): en 0.945/0.985 (0.662/0.968); de 0.873/0.923 (0.865/0.903); es 0.918/0.943
(0.901/0.926); fr 0.865/0.911 (0.876/0.925); it 0.862/0.906 (0.865/0.920); nl 0.794/0.840
(0.794/0.851); pl 0.837/0.890 (0.837/0.904); pt 0.857/0.894 (0.863/0.900); tr 0.852/0.899
(0.829/0.899). The eight others pooled 0.860/0.897 (0.854/0.895). Not the bar, but seen: fr,
it, nl and pl each lose 1.1-1.4 points at one rate.

**Bar 5 - missed in five small sets.** `eval/gates_families.sh`, catch rate at each language's
5% threshold, round 12 / round 16 / round 17: all 979 documents 90.7% / 91.1% / 91.4%. More
than 2 points below round 12: grok fr 90.0 / 90.0 / 80.0 (n=20, 2 documents), mistral en
100 / 100 / 90.9 (n=11, 1 document), grok de 83.3 / 85.7 / 78.6 (n=42, 2 documents), gpt fr
97.8 / 92.1 / 94.4 (n=89, 3 documents), grok es 80.6 / 86.1 / 77.8 (n=36, 1 document). Up by
more than 2: grok en +9.5, grok nl +6.9, grok it +5.0, claude en +3.3, mistral de +3.4, grok
pt +2.9, gpt nl +2.2, grok pl +2.2.

Bars 1, 2 and 4 hold; 3 and 5 miss. Under the rule above this goes to the owner with the
numbers. Against round 12 it trades a large English gain (TPR at 1% 66% to 95%, formal human
English no longer flagged) and better pooled detection for 4-5 points of whole-text colour in
French, Polish and Portuguese and a few documents in small Grok and French sets.
