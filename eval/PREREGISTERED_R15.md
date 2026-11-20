# Round 15, pre-registered 2026-11-19

Written before the job was launched and before round 12's windowed baseline below was
known. Nothing below is adjusted after the numbers are known.

## Why this round exists

Round 14 closed sentence localisation. The owner reopened the goal on 2026-11-19 with a
different unit: the reference tool marks passages, a few sentences to a paragraph at a
time, and rounds 9-14 only ever trained and measured single sentences. Two measurements
on round 12, taken the same day, motivate it:

- On the 1,282-document English mirror fixture (a 2-4 sentence generated passage on the
  same subject inserted into a held-out human document), the inserted passage cut out and
  scored on its own separates from equally long human runs of the same document at
  AUROC 0.931 dev / 0.929 test. Scored inside the document: 0.864 / 0.865.
- Scored on its own, every paragraph of the owner's article under ~55 words that scores
  high scores ~0.98, and most longer ones ~0.01. Short text has rarely been in training on
  its own, so the head has no calibrated answer for it.

## What changes

One thing: the training corpus gains chunk-level records from
`botest_training.mixed_chunks` (training splits only, no group shared with val, test,
held-out or any fixture):

- same-subject passages of 2-8 sentences from a generated document inserted into the
  human document of the same group, one or two per document, a third of the time as
  their own paragraph; and the reverse direction. 59,883 documents over nine languages.
- short single-label crops of 15-160 words, 6,000 human and 6,000 generated per language.

Round 12's corpus passes through unchanged (`hf_jobs/make_joint15.py`). Same encoder
(mmBERT-small), same loss, same epochs, same batch.

## Bars

Choices (window size, aggregation, cut) are made on the dev half (sha1(id) % 2 == 0) and
reported on the test half.

1. **Passage marking without known boundaries.** On the mirror fixture, score sliding
   windows of k sentences on their own and give each sentence the aggregate of the windows
   covering it (`winmirror.py` procedure, now `eval/chunk_mark.py`). Sentence AUROC on the
   test half must be **> 0.90 and at least 0.03 above round 12** under the same procedure.
2. **Short human text is not marked.** Human crops of 30-80 words from held-out human
   documents in the nine shipped languages, scored on their own: the share at or above the
   document `likely` threshold must be **<= 10% and no higher than round 12's**.
3. **The owner's article.** Agreement with the reference tool's marking over the 69
   probed sentences, AUROC **> 0.70**.
4. **Document gates hold.** Document AUROC >= 0.93 in every shipped language, worst dated
   domain false positives <= 5%, the standing gates.

Success: 1, 2 and 4. Bar 3 is one document and is reported either way; if 1, 2 and 4 pass
and 3 does not, round 15 ships chunk marking and the article result is stated plainly.
If 1 or 2 fails, round 12 keeps shipping and that is published.

One run against this register. A bar met only after changing the corpus and re-running
does not count.

## Cost

230,213 optimiser steps (52 balanced cells, top cell 70,835). At round 13's measured
7.3 steps a second on `a100-large` ($2.50/h) that is about 8.8 hours, about $22.
`train.py --max-hours 9.3` saves before the 10h job timeout: hard ceiling $25.
Approved by the owner on 2026-11-19 ("do that with the smaller model").
No generation spend: every record is built from data already paid for.

## Reproduce

    uv run python -m botest_training.mixed_chunks --data runs/v1/lang/<L>/data/train.jsonl \
        --lang <L> --out runs/v1/lang/<L>/mixed/chunks.jsonl
    uv run python -m botest_training.mixed_chunks --data runs/v1/data/train.jsonl \
        --lang en --out runs/v1/mixed_chunks/en.jsonl
    uv run python hf_jobs/make_joint15.py --joint12 runs/v1/lang/joint12 --out runs/v1/lang/joint15
    BOTEST_DATA=runs/v1/lang/joint15 BOTEST_UPLOAD_DATA=1 \
      BOTEST_TRAIN_ARGS="--epochs 2 --batch 32 --max-len 512 --max-hours 9.3" \
      hf_jobs/launch_round.sh r15 a100-large

## Round 12 baselines

Measured after the bars above were written and after the job was launched, before any
round 15 number existed.

- Bar 1, first 600 documents of the mirror fixture: windows of 3 sentences, mean over
  covering windows (best on dev, 0.846) gives **0.865** on test. Windows of 5: 0.732.
  Round 15 must exceed 0.90 on test (0.865 + 0.03 = 0.895 is below that).
- Bar 2, 2,629 human crops of 30-80 words from `heldout_hum` (150 documents a language,
  three crops each, seed 15), each language's own temperature and `moderate` threshold:
  **7.0%** overall (nl 3.7% to it 11.6%). Round 15 must stay at or below 7.0% overall.

## Result, 2026-11-19

Job 6afea184e41aae15936d29c8, 230,214 steps, about 9.1 hours, about $23.

| bar | round 12 | round 15 | needed | |
|---|---|---|---|---|
| 1. passage marking, windows of 3, test half | 0.865 | 0.862 | > 0.90 | missed |
| 2. short human crops marked | 7.0% | 2.5% (en 12.0%, up from 5.5%) | <= 7.0% | met overall, English worse |
| 3. owner's article vs reference marking | 0.37-0.58 | 0.44-0.62 by window size | > 0.70 | missed |
| 4. document gates | - | not run | - | moot |

Bar 1 missed: round 12 keeps shipping. Bar 2 is measured at each round's own refitted
thresholds, so part of the drop is the thresholds moving, not the scores. Chunk-level
training did not change how well sliding windows find an inserted passage at all.
