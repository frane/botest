# botest smoke eval

Smoke test on 4853 fixture paragraphs (4495 human, 358 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: mmbert-botest-v1-r17 @ abc32620dd4f
- calibration: v1-r17
- rules: pl structural-from-f25cc2dd941a45b0
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | pl human | pl llm |
|---|---|---|
| excess_vocab | 0% / 0.0 | 0% / 0.0 |
| triplet | 0% / 0.0 | 0% / 0.0 |
| contrastive_frame | 0% / 0.0 | 0% / 0.0 |
| emdash_density | 30% / 4.7 | 21% / 4.1 |
| sentence_length_uniformity | 3% / 0.3 | 26% / 2.2 |
| hedging_density | 0% / 0.0 | 0% / 0.0 |
| rhetorical_question_header | 1% / 0.0 | 1% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 | 0% / 0.0 |
| filler_adverb | 0% / 0.0 | 0% / 0.0 |
| bullet_uniformity | 0% / 0.0 | 0% / 0.0 |
| documents / words | 4495 / 561494 | 358 / 43421 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| pl | 0.975 | 0.594 | 0.975 | 2459 / 27697 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| pl | 356 / 4495 | 0.967 | 0.954 to 0.980 | 0.890 | 0.050 | 0.002 |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| pl | human | expository | 1500 | 0% |
| pl | human | legal | 1495 | 0% |
| pl | human | web | 1500 | 0% |
| pl | llm | expository | 122 | 74% |
| pl | llm | legal | 107 | 78% |
| pl | llm | web | 129 | 83% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| pl | 4853 | 100% | 0% | en 0% |

## Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

A language ships as supported only if it passes every gate on its own held-out set. The document AUROC bar is the one that decides it, and it is decided on the point estimate, which is how it was pre-registered: the interval in the document table is there to be read, not to rescue a number that missed.

| lang | doc AUROC (>= 0.93) | TPR at 5% FPR | worst dated domain FP (<= 5%) | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |
|---|---|---|---|---|---|---|
| pl | 0.967 pass | 0.890 | 0% expository pass | 0.013 pass | 0.975 pass | supported |

False positives are the human rows of the domain table above, one per domain, never averaged.

## Polished human text

Human documents a model rewrote, scored at the same threshold as the gate table: the share caught when one human document in twenty is flagged. These rows are not part of any gate, because rewritten human text is a different question from generated text.

| lang | documents | caught at 5% FPR |
|---|---|---|
| pl | 195 | 0.503 |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| pl | 0.971 pass | 3020 / 2279 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| pl | ai_in_human | 365 | 98% pass |
| pl | human_in_ai | 258 | 85% pass |

## Timing

Wall time per document on this machine, 4853 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.09 | 0.19 |
| full score (features + model + fusion) | 492.6 | 1521.9 |
