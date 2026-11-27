# botest smoke eval

Smoke test on 100 fixture paragraphs (0 human, 100 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: mmbert-botest-v1-r17 @ abc32620dd4f
- calibration: v1-r17
- rules: es structural-from-f25cc2dd941a45b0
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | es llm |
|---|---|
| excess_vocab | 0% / 0.0 |
| triplet | 1% / 0.1 |
| contrastive_frame | 0% / 0.0 |
| emdash_density | 2% / 0.3 |
| sentence_length_uniformity | 18% / 1.3 |
| hedging_density | 0% / 0.0 |
| rhetorical_question_header | 1% / 0.1 |
| paragraph_length_uniformity | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 |
| filler_adverb | 0% / 0.0 |
| bullet_uniformity | 0% / 0.0 |
| documents / words | 100 / 14342 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| es | n/a | n/a | n/a | 791 / 0 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| es | 100 / 0 | n/a | n/a | n/a | n/a | n/a |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| es | llm | expository | 17 | 82% |
| es | llm | forum | 11 | 91% |
| es | llm | legal | 22 | 77% |
| es | llm | literary | 14 | 86% |
| es | llm | news | 9 | 100% |
| es | llm | web | 27 | 100% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| es | 100 | 100% | 0% | - |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| es | 0.970 pass | 4513 / 2651 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| es | ai_in_human | 387 | 97% pass |
| es | human_in_ai | 377 | 91% pass |

## Timing

Wall time per document on this machine, 100 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.09 | 0.16 |
| full score (features + model + fusion) | 513.4 | 1227.0 |
