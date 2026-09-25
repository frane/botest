# Held-out evaluation

The numbers that count. Nothing in this set was available to training:

- generators: 12 model families and versions that produced no training data
  (GPT-OSS, Llama 4, Qwen 3.6, Kimi K2.6, MiniMax M2.7, GLM 5.2, Hunyuan 3,
  Step 3.5, MiMo, Apertus 70B, Gemma 3, Phi-4)
- prompts: instruction wording that never appears in training, and mirrors that
  continue an opening instead of restating a passage
- human text: arXiv abstracts and Stack Exchange posts, both verified pre-2022 per
  row, plus essay-mill prose whose dates cannot be verified (see training/DATING.md)

Model: round 7, mmBERT-small with a four-level token head, f32 through the shipped Rust
path. Round 6 was measured on the same sets and is not shipped: it removed the
penalty that surface attacks used to cost (eval/ATTACKED.md) and missed its
pre-registered clean bar by 0.3 points doing it. Reproduce either with:

    eval/round.sh r7        # clean and attacked sets, tables and operating point

## What it says, against the repository fixtures

Round 5 added forum and conversational human text (T1) and label smoothing with
per-language calibration on a wider domain mix (T2). The bars below were registered
in the channel before that data was generated.

| measure | round 4 | round 5 | round 7 | bar |
|---|---|---|---|---|
| sentence AUROC, en | 0.940 | 0.993 | 0.992 | none, reported |
| document AUROC, en | 0.939 | 0.986 | 0.988 | >= 0.93 pass |
| human flagged, forum posts | 28% | 0% | 0% | <= 5% pass |
| human flagged, technical prose | 3% | 3% | 2% | none, reported |
| human flagged, essay-mill prose (provenance unverified) | 12% | 9% | 7% | not a false-positive rate |
| generated caught, forum | 77% | 92% | 87% | none, reported |
| generated caught, technical | 93% | 95% | 93% | none, reported |
| generated caught, essay-mill | 97% | 98% | 97% | none, reported |
| sentence ECE | 0.116 FAIL | 0.020 | 0.014 | < 0.1 pass |

Round 7 trades a little recall in the forum domain for robustness: the same documents
after typos, homoglyphs, invisible characters and synonym swaps score the same as the
clean ones, where round 5 lost 5.2 points of recall to them (eval/ATTACKED.md).

The 28% forum false-positive rate was a gap in the training data, not a property of
the method: no forum writing had ever been in training. Adding verified pre-2022
forum and conversational text, and using it as the human side of mixed documents,
removed it without trading away recall, which rose in every domain.

What this does not say. The held-out generators are open-weights families; closed
frontier models appear in training and are therefore not part of this number. The
human side is three domains, all of them careful registers: there is no chat, no
messaging, no lowercase run-on writing, so the false-positive rate says nothing about
that register. Languages other than English are unmeasured here and the tool refuses
to judge them at all; the languages round (training/LANGUAGES.md) builds a frozen
held-out set per language and publishes a table for each, including the ones that
fail. And a false-positive rate measured on text that certainly predates generated
writing is the friendliest case: a 2026 forum post may contain generated passages, and
this evaluation cannot tell a true positive from a false one there.

## Full output

## Sentence-level AUROC

Every sentence inherits its document's label. `model` is the placeholder alone, `features` the rule layer alone, `fused` the final sentence score.

| lang | model | features | fused | sentences (generated / human) |
|---|---|---|---|---|
| en | 0.940 | 0.593 | 0.940 | 14229 / 35529 |
| de | n/a | n/a | n/a |  |

Document-level AUROC of the document score: en 0.939, de n/a.

## Documents at moderate or heavy, by domain

For human text this is the false-positive share; it is reported per domain on purpose.

| lang | label | domain | documents | moderate or heavy |
|---|---|---|---|---|
| en | human | essay_template | 1500 | 12% |
| en | human | forum | 1500 | 28% |
| en | human | technical | 1500 | 3% |
| en | llm | essay_template | 599 | 97% |
| en | llm | forum | 595 | 77% |
| en | llm | technical | 565 | 93% |

## Gates

Spec gates for slice 2. Sentence labels here come from document labels, so the AUROC row is a proxy until a human-annotated set exists.

| lang | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) |
|---|---|---|
| en | 0.116 FAIL | 0.940 pass |

False positives are the human rows of the domain table above, one per domain, never averaged.

## Localisation

Spliced documents only: provenance changes inside one text (fixtures/splice). Sentence AUROC here is the gate for `clear`; document AUROC says nothing about it.

| lang | localisation AUROC (> 0.85) | sentences (generated / human) |
|---|---|---|
| de | 0.942 pass | 242 / 183 |
| en | 0.994 pass | 322 / 203 |

| lang | direction | documents | inserted run stands out (> 80%) |
|---|---|---|---|
| de | ai_in_human | 24 | 92% pass |
| de | human_in_ai | 28 | 86% pass |
| en | ai_in_human | 27 | 100% pass |
| en | human_in_ai | 39 | 97% pass |

## Timing

Wall time per document on this machine, 6259 documents, release build recommended.

| stage | median ms | p95 ms |
|---|---|---|
| feature layer | 0.13 | 0.29 |
| full score (features + model + fusion) | 261.3 | 912.5 |
