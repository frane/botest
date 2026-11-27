# botest smoke eval

Smoke test on 100 fixture paragraphs (0 human, 100 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: botest-v1-r12 @ 16e00b5ba595
- calibration: v1-r12-refit
- rules: de 0dd7643d5ff786c5
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | de llm |
|---|---|
| excess_vocab | 4% / 0.4 |
| triplet | 36% / 3.9 |
| contrastive_frame | 9% / 0.9 |
| emdash_density | 9% / 1.0 |
| sentence_length_uniformity | 13% / 1.1 |
| hedging_density | 0% / 0.0 |
| rhetorical_question_header | 1% / 0.1 |
| paragraph_length_uniformity | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 |
| filler_adverb | 8% / 0.8 |
| bullet_uniformity | 0% / 0.0 |
| documents / words | 100 / 11952 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| de | n/a | n/a | n/a | 801 / 0 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| de | 100 / 0 | n/a | n/a | n/a | n/a | n/a |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| de | llm | expository | 12 | 100% |
| de | llm | legal | 28 | 96% |
| de | llm | literary | 26 | 100% |
| de | llm | news | 13 | 100% |
| de | llm | web | 21 | 100% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| de | 100 | 99% | 1% | - |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| de | 0.961 pass | 226 / 173 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| de | ai_in_human | 24 | 96% pass |
| de | human_in_ai | 28 | 86% pass |

## Timing

Wall time per document on this machine, 100 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.12 | 0.36 |
| full score (features + model + fusion) | 283.1 | 501.7 |
