# Robustness to surface attacks

The frozen attacked set is `training/runs/v1/heldout/test_attacked.jsonl`: every
document of the frozen held-out set, perturbed by `training/make_attacked_heldout.py`
with the five surface attacks in `training/src/botest_training/attacks.py` - character
typos, whitespace perturbation, synonym swap, homoglyph substitution and invisible
format characters. Human and generated documents are attacked alike, so perturbation
itself cannot be the cue. The set was written once, with a fixed seed, and is never
regenerated.

The measure is the true-positive rate at the operating point that gives 5% false
positives **on clean human text**. The threshold is fixed there and then applied
unchanged to the attacked set. Choosing a new threshold per set would let a detector
"survive" an attack by becoming more eager, which is not robustness.

Reproduce, whole sets, no sampling:

```sh
eval/round.sh r5      # or any round with a model in training/runs/v1/<round>/model
```

That writes `eval/runs/<round>/{clean,attacked}.{md,csv}` and prints the table below
from the two CSV files via `eval/tpr_at_fpr.py`.

## Round 9, ten languages

Round 7 and before were measured in English only. Five of the ten shipping languages had
no attacked set at all until 2026-10-06, so a robustness claim covering them would have
been a claim about one language with nine more implied. These are every language's own
frozen attacked set, built by `make_attacked_heldout.py` with a per-language seed, and
each is read at that language's own operating point.

English, on the shared frozen set:

| set | documents (generated / human) | TPR | FPR |
|---|---|---|---|
| clean | 1755 / 4500 | 0.970 | 0.050 |
| attacked | 1737 / 4500 | 0.969 | 0.049 |

Per attack, which no round before this could show. The pooled figure hid that the
synonym swap leaves 80% of the documents it is chosen for byte-identical, so a row equal
to the clean number could mean "survived" or "was never attacked":

| attack | TPR | FPR |
|---|---|---|
| typos | 0.974 | 0.051 |
| invisible characters | 0.975 | 0.061 |
| whitespace | 0.970 | 0.050 |
| synonym swap | 0.968 | 0.047 |
| homoglyphs | 0.967 | 0.046 |

The other languages, clean against attacked at each one's shipped threshold:

| lang | attacked documents | clean caught | attacked caught | change | human flagged, attacked |
|---|---|---|---|---|---|
| de | 362 | 90.1% | 90.1% | +0.0pp | 3.5% |
| es | 487 | 86.9% | 87.1% | +0.2pp | 1.6% |
| fr | 371 | 87.9% | 88.7% | +0.8pp | 3.1% |
| it | 362 | 84.0% | 84.5% | +0.6pp | 3.6% |
| nl | 369 | 83.5% | 83.7% | +0.3pp | 4.4% |
| pl | 356 | 87.6% | 87.1% | -0.6pp | 3.9% |
| pt | 350 | 86.6% | 86.6% | +0.0pp | 3.1% |
| tr | 357 | 82.9% | 83.5% | +0.6pp | 2.3% |

Nothing moves more than 0.8 points in either direction, and human text stays inside the
5% bar on the attacked sets as well as the clean ones. Surface attacks cost this detector
nothing, in nine languages rather than one.

**What these numbers do not cover outside English.** The synonym list is 33 English pairs,
so that attack never fires in another language; the homoglyph map substitutes Cyrillic
look-alikes for Latin letters, which works on Latin script but would barely touch Cyrillic
or Japanese. A non-English row here is four of five attack types, not five.
`make_attacked_heldout.py` prints how many documents each attack left byte-identical -
712 to 1,000 per language - so a row matching the clean number can be read honestly.

**Indonesian is still scoring** and will be added when it finishes rather than estimated.

## Round 5

Threshold at 5% false positives on clean human held-out: score 0.258.

| set | documents (generated / human) | TPR | FPR |
|---|---|---|---|
| clean | 1758 / 4500 | 0.975 | 0.050 |
| attacked | 1758 / 4500 | 0.923 | 0.038 |

The attacks cost 5.2 points of recall. They also push human text down: at the same
threshold the false-positive rate falls from 5.0% to 3.8%, because typos and odd
spacing make ordinary prose look less like model output too.

Document AUROC on the attacked set is 0.968 against 0.986 clean, and sentence ECE
0.036 against 0.020. The full tables are in `eval/runs/r5/`.

## Round 6

Round 6 trains on the same data with 35% of documents perturbed by the same attacks,
and with three auxiliary heads. Its own operating point, at 5% false positives on clean
human held-out, is score 0.443.

| set | documents (generated / human) | TPR | FPR |
|---|---|---|---|
| clean | 1758 / 4500 | 0.962 | 0.050 |
| attacked | 1758 / 4500 | 0.966 | 0.051 |

The attack penalty is gone: attacked recall is level with clean, and the human side
does not move either. Per domain, each round measured at its own operating point:

| round | domain | clean caught | attacked caught | clean human flagged | attacked human flagged |
|---|---|---|---|---|---|
| r5 | essay-mill | 99.2% | 95.3% | 11.4% | 8.8% |
| r5 | forum | 96.5% | 88.6% | 0.1% | 0.1% |
| r5 | technical | 96.8% | 92.9% | 3.4% | 2.6% |
| r6 | essay-mill | 98.3% | 98.5% | 10.1% | 10.7% |
| r6 | forum | 95.0% | 95.1% | 0.0% | 0.0% |
| r6 | technical | 95.4% | 96.1% | 4.8% | 4.5% |

The essay-mill rows are the ones whose dates cannot be verified, which is why the
overall 5% operating point sits where it does: on the two domains with verified dates
the flagged share is 0.0% and 4.8%.

The same model scored with no quantisation at all - every linear layer in f32 - gives
0.961 clean and 0.965 attacked, against 0.962 and 0.966 through the shipped Q8_0 path,
and the same document AUROC of 0.988. The rounding is not what costs the recall.

Round 6 bought attack invariance with about 1.3 points of clean recall and missed its
pre-registered clean bar of 0.965 by 0.3 points, which is inside the measurement noise
on 1758 documents and is still a miss. Round 5 remains the shipped model; the bar was
registered before the number existed and is not moved after it.

## Round 7, the shipped model

Round 6 with attack augmentation at 0.20 instead of 0.35, one change and nothing else,
and in f32 because Q8_0 does not fit this model (DEPENDENCIES.md). Its operating point
is score 0.353.

| set | documents (generated / human) | TPR | FPR |
|---|---|---|---|
| clean | 1758 / 4500 | 0.971 | 0.050 |
| attacked | 1758 / 4500 | 0.970 | 0.052 |

The attack penalty is 0.1 points, against 5.2 for round 5. Per domain at that operating
point, clean to attacked: essay-mill 97% to 97%, forum 87% to 89%, technical 93% to
94%; human flagged 7% to 7%, 0% to 0%, 2% to 2%. Document AUROC 0.988 on both sets,
sentence ECE 0.014, splice localisation 0.995 with the inserted run standing out in
100% of documents in both directions.

One generated document in each set (0.1%) comes back with no verdict rather than a
wrong one: it falls under the thirty-word floor. Refusals are not counted as catches or
as misses, and there are few enough of them here that it makes no difference to the
third decimal.

| round | TPR clean | TPR attacked | penalty |
|---|---|---|---|
| 5 | 0.975 | 0.923 | -5.2pp |
| 6 | 0.962 | 0.966 | +0.4pp |
| 7 | 0.971 | 0.970 | -0.1pp |
