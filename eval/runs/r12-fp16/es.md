# botest smoke eval

Smoke test on 9487 fixture paragraphs (8999 human, 488 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: botest-v1-r12 @ 16e00b5ba595
- calibration: v1-r12-refit
- rules: es structural-from-f25cc2dd941a45b0
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | es human | es llm |
|---|---|---|
| excess_vocab | 0% / 0.0 | 0% / 0.0 |
| triplet | 1% / 0.1 | 0% / 0.0 |
| contrastive_frame | 0% / 0.0 | 0% / 0.0 |
| emdash_density | 9% / 1.9 | 4% / 0.7 |
| sentence_length_uniformity | 3% / 0.2 | 16% / 0.8 |
| hedging_density | 0% / 0.0 | 0% / 0.0 |
| rhetorical_question_header | 0% / 0.0 | 1% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 | 0% / 0.0 |
| filler_adverb | 0% / 0.0 | 0% / 0.0 |
| bullet_uniformity | 0% / 0.0 | 0% / 0.0 |
| documents / words | 8999 / 1557940 | 488 / 94713 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| es | 0.976 | 0.550 | 0.976 | 3959 / 57656 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| es | 487 / 8999 | 0.976 | 0.967 to 0.986 | 0.926 | 0.050 | 0.003 |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| es | human | expository | 1500 | 7% |
| es | human | forum | 1500 | 3% |
| es | human | legal | 1499 | 3% |
| es | human | literary | 1500 | 6% |
| es | human | news | 1500 | 3% |
| es | human | web | 1500 | 4% |
| es | llm | expository | 77 | 87% |
| es | llm | forum | 63 | 98% |
| es | llm | legal | 80 | 91% |
| es | llm | literary | 81 | 93% |
| es | llm | news | 87 | 89% |
| es | llm | web | 100 | 94% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| es | 9487 | 98% | 2% | en 0%, fr 0%, tgl 0% |

## Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

A language ships as supported only if it passes every gate on its own held-out set. The document AUROC bar is the one that decides it, and it is decided on the point estimate, which is how it was pre-registered: the interval in the document table is there to be read, not to rescue a number that missed.

| lang | doc AUROC (>= 0.93) | TPR at 5% FPR | worst dated domain FP (<= 5%) | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |
|---|---|---|---|---|---|---|
| es | 0.976 pass | 0.926 | 7% expository FAIL | 0.005 pass | 0.976 pass | NOT SUPPORTED |

False positives are the human rows of the domain table above, one per domain, never averaged.

## Polished human text

Human documents a model rewrote, scored at the same threshold as the gate table: the share caught when one human document in twenty is flagged. These rows are not part of any gate, because rewritten human text is a different question from generated text.

| lang | documents | caught at 5% FPR |
|---|---|---|
| es | 283 | 0.551 |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| es | 0.983 pass | 4513 / 2651 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| es | ai_in_human | 387 | 98% pass |
| es | human_in_ai | 377 | 90% pass |

## Timing

Wall time per document on this machine, 9487 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.10 | 0.27 |
| full score (features + model + fusion) | 420.3 | 1409.6 |
