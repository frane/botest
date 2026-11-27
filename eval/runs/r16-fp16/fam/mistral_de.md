# botest smoke eval

Smoke test on 29 fixture paragraphs (0 human, 29 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: mmbert-botest-v1-r16 @ abc32620dd4f
- calibration: v1-r16
- rules: de 0dd7643d5ff786c5
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | de llm |
|---|---|
| excess_vocab | 3% / 0.3 |
| triplet | 24% / 2.7 |
| contrastive_frame | 14% / 2.7 |
| emdash_density | 28% / 5.0 |
| sentence_length_uniformity | 14% / 1.3 |
| hedging_density | 0% / 0.0 |
| rhetorical_question_header | 0% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 |
| filler_adverb | 3% / 1.0 |
| bullet_uniformity | 0% / 0.0 |
| documents / words | 29 / 3014 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| de | n/a | n/a | n/a | 190 / 0 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| de | 29 / 0 | n/a | n/a | n/a | n/a | n/a |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| de | llm | expository | 3 | 67% |
| de | llm | legal | 6 | 100% |
| de | llm | literary | 11 | 100% |
| de | llm | news | 5 | 100% |
| de | llm | web | 4 | 75% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| de | 29 | 97% | 3% | - |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| de | 0.953 pass | 226 / 173 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| de | ai_in_human | 24 | 92% pass |
| de | human_in_ai | 28 | 82% pass |

## Timing

Wall time per document on this machine, 29 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.12 | 0.74 |
| full score (features + model + fusion) | 509.5 | 1079.6 |
