# Smoke run record

Produced by `./run.sh smoke` on 2026-09-22 (M2 Pro, MPS): mmBERT-small, RLCD loss, 300 steps, batch 8, 256 tokens, 3.4k training rows from configs/smoke.yaml with the repository fixtures held out. These numbers check the pipeline. They are not results about the real model.

## Calibration
Fitted on 468 validation documents.

| lang | tokens | T | thresholds | sentence ECE | sentences |
|---|---|---|---|---|---|
| de | 8599 | 0.250 | 0.050 / 0.075 / 0.100 | 0.000 | 298 |
| en | 77800 | 1.024 | 0.250 / 0.275 / 0.300 | 0.014 | 3108 |

## Test split (same sources as training)
### Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| en | 0.905 | 0.574 | 0.906 | 2585 / 973 |
| de | 0.666 | 0.525 | 0.666 | 234 / 309 |

Document-level AUROC of the document score: en 0.878, de 0.495.

### Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| de | human | expository | 32 | 0% |
| de | human | fiction | 24 | 0% |
| de | human | legal | 35 | 0% |
| de | llm | fiction | 24 | 0% |
| de | llm | legal | 10 | 0% |
| en | human | abstracts | 12 | 42% |
| en | human | cmv | 2 | 100% |
| en | human | eli5 | 3 | 67% |
| en | human | essay | 24 | 8% |
| en | human | expository | 6 | 0% |
| en | human | fiction | 6 | 0% |
| en | human | legal | 34 | 0% |
| en | human | qa | 50 | 0% |
| en | human | roct | 3 | 0% |
| en | human | sci | 1 | 100% |
| en | human | squad | 5 | 20% |
| en | human | tldr | 3 | 0% |
| en | human | wp | 3 | 0% |
| en | human | xsum | 2 | 0% |
| en | human | yelp | 1 | 100% |
| en | llm | abstracts | 93 | 100% |
| en | llm | books | 35 | 100% |
| en | llm | cmv | 52 | 88% |
| en | llm | essay | 24 | 4% |
| en | llm | expository | 6 | 17% |
| en | llm | fiction | 6 | 0% |
| en | llm | legal | 14 | 0% |
| en | llm | qa | 56 | 100% |

### Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

| lang | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) |
|---|---|---|
| de | 0.431 FAIL | 0.666 FAIL |
| en | 0.108 FAIL | 0.906 pass |

False positives are the human rows of the domain table above, one per domain, never averaged.

### Timing

## Repository fixtures (held out, 2026 generators)
### Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| en | 0.367 | 0.542 | 0.367 | 332 / 190 |
| de | 0.560 | 0.523 | 0.560 | 234 / 159 |

Document-level AUROC of the document score: en 0.361, de 0.500.

### Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| de | human | fiction | 24 | 0% |
| de | human | legal | 10 | 0% |
| de | llm | fiction | 24 | 0% |
| de | llm | legal | 10 | 0% |
| en | human | essay | 24 | 8% |
| en | human | expository | 6 | 0% |
| en | human | fiction | 6 | 0% |
| en | human | legal | 14 | 0% |
| en | llm | essay | 24 | 4% |
| en | llm | expository | 6 | 17% |
| en | llm | fiction | 6 | 0% |
| en | llm | legal | 14 | 0% |

### Polished pairs

Human paragraphs and a model's revision of each, by pass (see fixtures/README.md).

| lang | pass | pairs | word edit ratio | jaccard distance | mean score human | mean score revised | revised scores higher |
|---|---|---|---|---|---|---|---|
| en | polish | 13 | 0.133 | 0.159 | 0.088 | 0.085 | 23% |
| en | rewrite | 13 | 0.378 | 0.414 | 0.088 | 0.091 | 46% |
| de | polish | 9 | 0.023 | 0.004 | 0.000 | 0.000 | 0% |
| de | rewrite | 9 | 0.165 | 0.218 | 0.000 | 0.000 | 0% |

### Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

| lang | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) |
|---|---|---|
| de | 0.595 FAIL | 0.560 FAIL |
| en | 0.599 FAIL | 0.367 FAIL |

False positives are the human rows of the domain table above, one per domain, never averaged.

### Timing

## Reading

On the held-out fixtures the smoke model ranks 2026 generated English below pre-2022 human prose (sentence AUROC 0.367), where the placeholder reached 0.789. Public detection sets from 2022 and 2023 generators do not teach this model what current generators write. The gap generation in run.sh v1 (2026 models, German, polished text) carries the plan, and training without it would waste the budget. German fails everywhere because the smoke data holds no German generated text once the fixtures are held out.
