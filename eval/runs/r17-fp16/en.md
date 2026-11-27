# botest smoke eval

Smoke test on 6259 fixture paragraphs (4500 human, 1759 generated) and 0 polished pairs. Not a benchmark: the set is small, hand-assembled and shares its authors with the rules. It checks that the pipeline runs end to end and moves in the expected direction.

- model: mmbert-botest-v1-r17 @ abc32620dd4f
- calibration: v1-r17
- rules: en f25cc2dd941a45b0
- format: plain; languages given, not guessed

## Signal hit rates

Share of documents with at least one hit, then hits per 1000 words.

| signal | en human | en llm |
|---|---|---|
| excess_vocab | 7% / 0.7 | 42% / 6.3 |
| triplet | 15% / 1.0 | 30% / 2.3 |
| contrastive_frame | 3% / 0.2 | 14% / 1.0 |
| emdash_density | 3% / 0.3 | 19% / 2.5 |
| sentence_length_uniformity | 20% / 1.2 | 28% / 1.6 |
| hedging_density | 0% / 0.0 | 0% / 0.0 |
| rhetorical_question_header | 0% / 0.0 | 0% / 0.0 |
| paragraph_length_uniformity | 0% / 0.0 | 0% / 0.0 |
| sycophantic_opener | 0% / 0.0 | 0% / 0.0 |
| chatbot_closer | 1% / 0.0 | 1% / 0.0 |
| filler_adverb | 14% / 1.0 | 27% / 2.0 |
| bullet_uniformity | 0% / 0.0 | 0% / 0.0 |
| documents / words | 4500 / 759916 | 1759 / 293570 |

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| en | 0.996 | 0.596 | 0.996 | 13766 / 34080 |

## Document-level scores

One row per language present in the data. `TPR at 5% FPR` uses a threshold taken from this language's own human documents, so it says what share of generated text is caught when one human document in twenty is flagged. The interval is Hanley and McNeil's, at 95%; held-out sets differ in size by more than a factor of two, and a language with a few hundred generated documents has a wider interval than the digits suggest.

| lang | documents (generated / human) | doc AUROC | 95% interval | TPR | FPR achieved | threshold |
|---|---|---|---|---|---|---|
| en | 1758 / 4500 | 0.995 | 0.993 to 0.997 | 0.985 | 0.050 | 0.008 |

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| en | human | essay_template | 1500 | 2% |
| en | human | forum | 1500 | 0% |
| en | human | technical | 1500 | 1% |
| en | llm | essay_template | 599 | 97% |
| en | llm | forum | 595 | 95% |
| en | llm | technical | 565 | 91% |

## Language detection

The language guessed from the text alone, against the language the row declares. This is what a reader gets when they paste something in without saying what it is, so a language the model covers but the guesser cannot name is not reachable: it is refused with `und`.

| declared | documents | identified correctly | unidentified | named as something else |
|---|---|---|---|---|
| en | 6259 | 100% | 0% | de 0% |

## Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

A language ships as supported only if it passes every gate on its own held-out set. The document AUROC bar is the one that decides it, and it is decided on the point estimate, which is how it was pre-registered: the interval in the document table is there to be read, not to rescue a number that missed.

| lang | doc AUROC (>= 0.93) | TPR at 5% FPR | worst dated domain FP (<= 5%) | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |
|---|---|---|---|---|---|---|
| en | 0.995 pass | 0.985 | 1% technical pass | 0.017 pass | 0.996 pass | supported |

False positives are the human rows of the domain table above, one per domain, never averaged.

Outside the bar because their dates cannot be verified per row (training/DATING.md): en essay_template 2% of 1500. A human source that may itself contain generated passages cannot settle whether a flag there is a false positive.

## Polished human text

Human documents a model rewrote, scored at the same threshold as the gate table: the share caught when one human document in twenty is flagged. These rows are not part of any gate, because rewritten human text is a different question from generated text.

| lang | documents | caught at 5% FPR |
|---|---|---|
| en | 1451 | 0.673 |

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| en | 0.996 pass | 312 / 202 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| en | ai_in_human | 27 | 96% pass |
| en | human_in_ai | 39 | 100% pass |

## Timing

Wall time per document on this machine, 6259 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.14 | 0.29 |
| full score (features + model + fusion) | 656.7 | 1457.8 |
