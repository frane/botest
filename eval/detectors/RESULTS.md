# Open detectors on the same data

Every detector below is run on this project's frozen held-out set and its splice
fixtures, with the same measures. Detectors are named by method and Hugging Face
path. The held-out set was built for this project, so it is our set and not a
neutral benchmark: it holds generator families none of these detectors chose.

| detector | document AUROC | TPR at 5% FPR | sentence AUROC in spliced text | inserted run stands out |
|---|---|---|---|---|
| this project, round 7 | 0.988 | 0.971 | 0.995 | 100% / 100% |
| deberta (desklib/ai-text-detector-v1.01) | 0.958 | 0.852 | 0.723 | 30% |
| onnx (placeholder-roberta-int8) | 0.810 | 0.478 | 0.740 | 28% |

Human text a model revised, at each detector's own 5% operating point:

| detector | polished documents caught |
|---|---|
| deberta (desklib/ai-text-detector-v1.01) | 43.8% of 1451 |
| onnx (placeholder-roberta-int8) | 18.2% of 1200 |

## What this does and does not show

It is our set. The held-out generators are families that produced no training data for
*this* detector; the other two had no say in the choice, and a document classifier
trained in 2024 meets 2026 open-weights output here. Read the document columns as "on
2026 text this project collected", not as a ranking.

What the sentence columns show is not about training data. A document classifier run
once per sentence is what the per-sentence tools built on these weights do, and it is
what the splice fixtures were built to test: a human text with a generated run inside
it, or the other way round. Both open detectors land near 0.72-0.74 sentence AUROC and
point at the inserted run in fewer than a third of documents - close to what picking a
run at random would give. A model trained on token-level targets is at 0.996 and 100%.
That difference is the reason this project trains a token head instead of calling a
document classifier once per sentence, and it was the first thing round 3 got wrong and
round 4 fixed.

The revised-text line is the uncomfortable one for everybody: human writing that a
model has polished is caught 44% of the time by the strongest open detector at its own
5% operating point. This project does not report a single number there either; the
`polished` rows carry a known edit ratio and are scored as pairs in eval/RESULTS.md,
because "how much of this was rewritten" is a different question from "was this
written by a model", and a single percentage would blur the two.

Reproduce:

```sh
uv run eval/detectors/compare.py --detector deberta --out eval/detectors/scores_deberta.json
uv run eval/detectors/compare.py --detector onnx --out eval/detectors/scores_onnx.json
uv run eval/detectors/analyse.py --ours eval/runs/r7_f32/clean.csv --ours-name "this project, round 7"
```
