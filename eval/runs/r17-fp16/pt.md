# botest smoke eval

Smoke test on 7836 fixture paragraphs (7483 human, 353 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: mmbert-botest-v1-r17 @ abc32620dd4f
- calibration: v1-r17
- rules: pt structural-from-f25cc2dd941a45b0
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | pt human | pt llm |
|---|---|---|
| excess_vocab | 0% / 0.0 | 0% / 0.0 |
| triplet | 1% / 0.1 | 0% / 0.0 |
| contrastive_frame | 0% / 0.0 | 0% / 0.0 |
| emdash_density | 10% / 2.0 | 4% / 0.5 |
| sentence_length_uniformity | 4% / 0.3 | 20% / 1.3 |
| hedging_density | 0% / 0.0 | 0% / 0.0 |
| rhetorical_question_header | 1% / 0.1 | 0% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 | 0% / 0.0 |
| filler_adverb | 0% / 0.0 | 0% / 0.0 |
| bullet_uniformity | 0% / 0.0 | 0% / 0.0 |
| documents / words | 7483 / 962826 | 353 / 53882 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| pt | 0.974 | 0.562 | 0.974 | 2487 / 36279 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| pt | 350 / 7482 | 0.967 | 0.954 to 0.980 | 0.894 | 0.050 | 0.002 |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| pt | human | expository | 1500 | 0% |
| pt | human | forum | 1500 | 0% |
| pt | human | legal | 1492 | 0% |
| pt | human | literary | 1491 | 0% |
| pt | human | web | 1500 | 0% |
| pt | llm | expository | 73 | 71% |
| pt | llm | forum | 72 | 78% |
| pt | llm | legal | 55 | 73% |
| pt | llm | literary | 74 | 91% |
| pt | llm | web | 79 | 82% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| pt | 7836 | 99% | 1% | en 0%, es 0%, ru 0% |

## Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

A language ships as supported only if it passes every gate on its own held-out set. The document AUROC bar is the one that decides it, and it is decided on the point estimate, which is how it was pre-registered: the interval in the document table is there to be read, not to rescue a number that missed.

| lang | doc AUROC (>= 0.93) | TPR at 5% FPR | worst dated domain FP (<= 5%) | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |
|---|---|---|---|---|---|---|
| pt | 0.967 pass | 0.894 | 0% expository pass | 0.008 pass | 0.974 pass | supported |

False positives are the human rows of the domain table above, one per domain, never averaged.

## Polished human text

Human documents a model rewrote, scored at the same threshold as the gate table: the share caught when one human document in twenty is flagged. These rows are not part of any gate, because rewritten human text is a different question from generated text.

| lang | documents | caught at 5% FPR |
|---|---|---|
| pt | 211 | 0.479 |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| pt | 0.976 pass | 3079 / 2482 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| pt | ai_in_human | 390 | 99% pass |
| pt | human_in_ai | 260 | 88% pass |

## Timing

Wall time per document on this machine, 7836 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.09 | 0.19 |
| full score (features + model + fusion) | 532.4 | 1350.2 |
