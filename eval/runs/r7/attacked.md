# botest smoke eval

Smoke test on 6259 fixture paragraphs (4500 human, 1759 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: mmbert-botest-v1-r7 @ abc32620dd4f
- calibration: v1-r7
- rules: en f25cc2dd941a45b0, de 0dd7643d5ff786c5
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | en human | en llm |
|---|---|---|
| excess_vocab | 6% / 0.5 | 38% / 5.4 |
| triplet | 15% / 1.0 | 28% / 2.2 |
| contrastive_frame | 3% / 0.2 | 13% / 0.8 |
| emdash_density | 3% / 0.3 | 19% / 2.5 |
| sentence_length_uniformity | 19% / 1.2 | 26% / 1.6 |
| hedging_density | 0% / 0.0 | 0% / 0.0 |
| rhetorical_question_header | 0% / 0.0 | 0% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 | 0% / 0.0 |
| filler_adverb | 12% / 0.9 | 23% / 1.7 |
| bullet_uniformity | 0% / 0.0 | 0% / 0.0 |
| documents / words | 4500 / 761922 | 1759 / 294557 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| en | 0.992 | 0.590 | 0.992 | 13650 / 33808 |
| de | n/a | n/a | n/a |  |

Document-level AUROC of the document score: en 0.988, de n/a.

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| en | human | essay_template | 1500 | 8% |
| en | human | forum | 1500 | 0% |
| en | human | technical | 1500 | 2% |
| en | llm | essay_template | 599 | 97% |
| en | llm | forum | 595 | 88% |
| en | llm | technical | 565 | 93% |

## Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

| lang | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) |
|---|---|---|
| en | 0.015 pass | 0.992 pass |

False positives are the human rows of the domain table above, one per domain, never averaged.

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| de | 0.944 pass | 226 / 173 |
| en | 0.996 pass | 312 / 202 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| de | ai_in_human | 24 | 100% pass |
| de | human_in_ai | 28 | 86% pass |
| en | ai_in_human | 27 | 100% pass |
| en | human_in_ai | 39 | 97% pass |

## Timing

Wall time per document on this machine, 6259 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.15 | 0.37 |
| full score (features + model + fusion) | 330.4 | 940.7 |
