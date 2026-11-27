# botest smoke eval

Smoke test on 6367 fixture paragraphs (5998 human, 369 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: mmbert-botest-v1-r16 @ abc32620dd4f
- calibration: v1-r16
- rules: nl structural-from-f25cc2dd941a45b0
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | nl human | nl llm |
|---|---|---|
| excess_vocab | 0% / 0.0 | 0% / 0.0 |
| triplet | 1% / 0.1 | 0% / 0.0 |
| contrastive_frame | 0% / 0.0 | 0% / 0.0 |
| emdash_density | 10% / 1.9 | 4% / 0.6 |
| sentence_length_uniformity | 5% / 0.4 | 27% / 2.2 |
| hedging_density | 0% / 0.0 | 0% / 0.0 |
| rhetorical_question_header | 0% / 0.0 | 1% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 | 0% / 0.0 |
| chatbot_closer | 0% / 0.0 | 0% / 0.0 |
| filler_adverb | 0% / 0.0 | 0% / 0.0 |
| bullet_uniformity | 0% / 0.0 | 0% / 0.0 |
| documents / words | 5998 / 750170 | 369 / 46389 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| nl | 0.934 | 0.592 | 0.934 | 2432 / 34871 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| nl | 369 / 5998 | 0.929 | 0.911 to 0.947 | 0.843 | 0.049 | 0.004 |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| nl | human | expository | 1500 | 0% |
| nl | human | legal | 1498 | 1% |
| nl | human | literary | 1500 | 0% |
| nl | human | web | 1500 | 0% |
| nl | llm | expository | 100 | 76% |
| nl | llm | legal | 85 | 86% |
| nl | llm | literary | 81 | 75% |
| nl | llm | web | 103 | 79% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| nl | 6367 | 94% | 6% | afr 0%, fr 0%, pt 0% |

## Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

A language ships as supported only if it passes every gate on its own held-out set. The document AUROC bar is the one that decides it, and it is decided on the point estimate, which is how it was pre-registered: the interval in the document table is there to be read, not to rescue a number that missed.

| lang | doc AUROC (>= 0.93) | TPR at 5% FPR | worst dated domain FP (<= 5%) | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |
|---|---|---|---|---|---|---|
| nl | 0.929 FAIL | 0.843 | 1% legal pass | 0.011 pass | 0.934 pass | NOT SUPPORTED |

False positives are the human rows of the domain table above, one per domain, never averaged.

## Polished human text

Human documents a model rewrote, scored at the same threshold as the gate table: the share caught when one human document in twenty is flagged. These rows are not part of any gate, because rewritten human text is a different question from generated text.

| lang | documents | caught at 5% FPR |
|---|---|---|
| nl | 216 | 0.449 |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| nl | 0.936 pass | 3095 / 2590 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| nl | ai_in_human | 398 | 97% pass |
| nl | human_in_ai | 307 | 84% pass |

## Timing

Wall time per document on this machine, 6367 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.08 | 0.16 |
| full score (features + model + fusion) | 523.9 | 1605.9 |
