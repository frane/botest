# Round 14, pre-registered 2026-11-18

Written before the job was launched. The last training round: if it misses, round 12
keeps shipping and sentence marking stays as it is.

## What changes

One thing: the encoder. `jhu-clsp/mmBERT-base` instead of `jhu-clsp/mmBERT-small`, trained
on round 12's own corpus (`runs/v1/lang/joint12`) with round 12's arguments
(`--epochs 2 --batch 32 --max-len 512`). Same data, same loss, same calibration fitter.

Why: on 2026-11-17 every training-free change was measured against r12 and none moved
localisation on co-written text - five token aggregations, sentence-alone, 3- to
15-sentence windows, paragraph units, document-relative scores, and a separate causal-LM
predictability signal (0.53-0.57). Round 13 changed the data and did not move it either.
Model capacity is the one input not yet varied.

## Bars

1. **Agreement with a paid tool's sentence highlighting on the owner's co-written article
   > 0.70** (AUROC over the 67 sentences read off its screenshots on 2026-10-08; r12 0.50).
   This is the goal the round exists for. 67 sentences from one document is a small sample,
   which is why the bar is a large move and not a small one.
2. **Same-topic passage localisation > 0.88** on the 1,282-document fixture built from the
   frozen English held-out set (a model-written passage on the same subject inserted into
   the human text; r12 0.848).
3. **`fixtures/splice_ontopic` localisation > 0.70** (r12 0.629).
4. **Document AUROC >= 0.93 in every shipped language and worst dated-domain false
   positives <= 5%**, the standing gates.

Success: bar 1, and bar 2 or 3, with bar 4 held. Anything else: round 12 keeps shipping,
the number is published, and there is no round 15 for this goal.

## Cost

`a100-large`, $2.50/hour. Round 13 ran 210,714 steps at 7.3/s on mmBERT-small; base is
about 2.6x the encoder compute, so ~21h, ~$53. `--max-hours 24` stops training and saves;
job timeout 27h, hard ceiling $67.50, inside the $70 the owner approved on 2026-11-18.

## Result, 2026-11-19

Job `6afd7ce24643bac7ac6343ea`, 210,700 steps at 4.8/s, ~12h, ~$31. Measured with the same
scorer for both models (held-out half where the fixture is split):

| bar | r12 | r14 | needed | |
|---|---|---|---|---|
| 1. article vs paid highlighting, whole article in context | 0.545 | 0.495 | > 0.70 | miss |
| 1. same, best of sentence-alone / 3 / 5-sentence windows | 0.542 | 0.561 | > 0.70 | miss |
| 2. same-topic passage localisation | 0.848 | 0.856 | > 0.88 | miss |
| 3. `fixtures/splice_ontopic` | 0.639 | 0.635 | > 0.70 | miss |
| 4. document gates | - | not run | | moot |

Bars 1-3 missed; four times the encoder compute changed nothing measurable. Round 12
keeps shipping and, as written above, there is no round 15 for this goal.
