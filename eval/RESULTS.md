# bloat-clearing smoke eval

Smoke test on 168 fixture paragraphs (84 human, 84 generated) and 44 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: placeholder-roberta-int8 @ b9aa251e5bcd
- calibration: placeholder-0 (not fitted)
- rules: en 4492ca2db31af6c9, de b628f2a6f0715a4c
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | de human | de llm | en human | en llm |
|---|---|---|---|---|
| excess_vocab | 0% / 0.0 | 0% / 0.0 | 2% / 0.4 | 4% / 0.4 |
| triplet | 21% / 2.4 | 21% / 1.7 | 20% / 2.2 | 30% / 3.1 |
| contrastive_frame | 0% / 0.0 | 6% / 0.5 | 6% / 0.6 | 10% / 0.7 |
| emdash_density | 9% / 1.2 | 15% / 1.2 | 10% / 2.0 | 22% / 2.4 |
| sentence_length_uniformity | 3% / 0.3 | 21% / 1.7 | 8% / 0.8 | 22% / 1.6 |
| hedging_density | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 |
| rhetorical_question_header | 3% / 0.3 | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 |
| filler_adverb | 9% / 0.9 | 3% / 0.2 | 8% / 1.2 | 20% / 1.4 |
| bullet_uniformity | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 | 0% / 0.0 |
| documents / words | 34 / 3273 | 34 / 4149 | 50 / 5068 | 50 / 7068 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| en | 0.789 | 0.542 | 0.769 | 332 / 190 |
| de | n/a | 0.523 | 0.523 | 234 / 159 |

Document-level AUROC of the document score: en 0.814, de 0.566.

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| de | human | fiction | 24 | 4% |
| de | human | legal | 10 | 0% |
| de | llm | fiction | 24 | 0% |
| de | llm | legal | 10 | 0% |
| en | human | essay | 24 | 29% |
| en | human | expository | 6 | 67% |
| en | human | fiction | 6 | 50% |
| en | human | legal | 14 | 93% |
| en | llm | essay | 24 | 96% |
| en | llm | expository | 6 | 100% |
| en | llm | fiction | 6 | 50% |
| en | llm | legal | 14 | 93% |

## Polished pairs

Human paragraphs and a model's revision of each, by pass (see fixtures/README.md).

| lang | pass | pairs | word edit ratio | jaccard distance | mean score human | mean score revised | revised scores higher |
|---|---|---|---|---|---|---|---|
| en | polish | 13 | 0.133 | 0.159 | 0.368 | 0.444 | 85% |
| en | rewrite | 13 | 0.378 | 0.414 | 0.368 | 0.490 | 92% |
| de | polish | 9 | 0.023 | 0.004 | 0.047 | 0.052 | 11% |
| de | rewrite | 9 | 0.165 | 0.218 | 0.047 | 0.041 | 11% |

## Timing

Wall time per document on this machine, 168 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.11 | 0.30 |
| full score (features + model + fusion) | 125.1 | 303.3 |
