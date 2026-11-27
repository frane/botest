# botest smoke eval

Smoke test on 7860 fixture paragraphs (7498 human, 362 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: mmbert-botest-v1-r17 @ abc32620dd4f
- calibration: v1-r17
- rules: de 0dd7643d5ff786c5
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | de human | de llm |
|---|---|---|
| excess_vocab | 3% / 0.2 | 18% / 1.6 |
| triplet | 22% / 1.5 | 38% / 3.0 |
| contrastive_frame | 5% / 0.3 | 31% / 2.9 |
| emdash_density | 13% / 1.9 | 17% / 2.8 |
| sentence_length_uniformity | 4% / 0.2 | 20% / 1.0 |
| hedging_density | 0% / 0.0 | 0% / 0.0 |
| rhetorical_question_header | 1% / 0.0 | 0% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 | 0% / 0.0 |
| filler_adverb | 11% / 0.8 | 13% / 0.8 |
| bullet_uniformity | 0% / 0.0 | 0% / 0.0 |
| documents / words | 7498 / 1374157 | 362 / 71950 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| de | 0.988 | 0.598 | 0.988 | 4058 / 70404 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| de | 362 / 7497 | 0.980 | 0.970 to 0.990 | 0.923 | 0.050 | 0.007 |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| de | human | expository | 1500 | 0% |
| de | human | legal | 1498 | 1% |
| de | human | literary | 1500 | 1% |
| de | human | news | 1500 | 0% |
| de | human | web | 1500 | 0% |
| de | llm | expository | 67 | 67% |
| de | llm | legal | 67 | 93% |
| de | llm | literary | 76 | 80% |
| de | llm | news | 76 | 93% |
| de | llm | web | 76 | 83% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| de | 7860 | 100% | 0% | en 0%, fr 0%, lav 0% |

## Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

A language ships as supported only if it passes every gate on its own held-out set. The document AUROC bar is the one that decides it, and it is decided on the point estimate, which is how it was pre-registered: the interval in the document table is there to be read, not to rescue a number that missed.

| lang | doc AUROC (>= 0.93) | TPR at 5% FPR | worst dated domain FP (<= 5%) | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |
|---|---|---|---|---|---|---|
| de | 0.980 pass | 0.923 | 1% literary pass | 0.005 pass | 0.988 pass | supported |

False positives are the human rows of the domain table above, one per domain, never averaged.

## Polished human text

Human documents a model rewrote, scored at the same threshold as the gate table: the share caught when one human document in twenty is flagged. These rows are not part of any gate, because rewritten human text is a different question from generated text.

| lang | documents | caught at 5% FPR |
|---|---|---|
| de | 217 | 0.530 |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| de | 0.952 pass | 226 / 173 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| de | ai_in_human | 24 | 83% pass |
| de | human_in_ai | 28 | 89% pass |

## Timing

Wall time per document on this machine, 7860 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.16 | 0.52 |
| full score (features + model + fusion) | 821.8 | 3210.8 |
