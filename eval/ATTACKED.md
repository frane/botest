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
