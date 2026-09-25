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
