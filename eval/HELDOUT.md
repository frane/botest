# Held-out evaluation

The numbers that count. Nothing in these sets was available to training: the generators
are families that produced no training data, the prompt wording never appears in
training, and every human row is dated before 2022 except where a source says otherwise.

Model: **round 9**, mmBERT-small with a four-level token head, f32 through the shipped
Rust path. Ten languages ship; Japanese, Chinese and Russian were measured, failed, and
ship as not supported. Reproduce with:

    eval/gates_langs.sh training/runs/v1/r9/model    # every language, its own frozen set
    eval/round.sh r9                                 # English clean and attacked

Each language is measured on its own frozen held-out set, never a shared one. English is
the exception: it keeps the shared set so it stays comparable with rounds 4 to 7.

## Every shipping language

| lang | documents (generated / human) | document AUROC | generated caught | worst dated domain |
|---|---|---|---|---|
| en | 1758 / 4500 | 0.988 | 97.7% | 4.9% (technical) |
| de | 362 / 7497 | 0.965 | 90.1% | 3.3% (literary) |
| es | 487 / 8999 | 0.945 | 86.9% | 1.4% (literary) |
| fr | 371 / 7498 | 0.938 | 87.9% | 3.2% (literary) |
| it | 362 / 5995 | 0.939 | 84.0% | 2.8% (literary) |
| nl | 369 / 5998 | 0.924 | 83.5% | 4.0% (web) |
| pl | 356 / 4495 | 0.944 | 87.6% | 3.7% (web) |
| pt | 350 / 7482 | 0.926 | 86.6% | 3.0% (web) |
| tr | 357 / 4500 | 0.930 | 82.9% | 2.5% (web) |
| id | 374 / 4499 | 0.936 | 87.4% | 2.9% (web) |

"Worst dated domain" is the highest false-positive rate of any human domain whose rows
can be dated per row, named, and never averaged with the others - an average hides the
domain that is failing. English essay-mill prose is reported separately at 12.9% and
excluded from the bar, because those rows cannot be dated and a flag on undated human
text may be a true positive (training/DATING.md).

## What it does not say

- **Human text a model edited is caught far less often**, and the lighter the edit the
  less often: 6.5% under a tenth of the words changed, 26.4% at 30-50%, 68.6% above half.
  Round 9 added 24,000 lightly edited documents and the number did not move. A document
  whose author wrote nine words in ten carries little to find.
- **Casual and correspondence registers are unmeasured.** Every human document here is a
  published document - encyclopaedia, news, legal, forum answers, literary. A social post
  or an email is neither, and both are missed. That work is in progress and is not
  claimed here.
- The held-out generators are open-weights families; closed frontier models appear in
  training and are not part of these numbers.
- Three languages fail and say so rather than guessing: Japanese 0.909, Chinese 0.859,
  Russian 0.678. The split is by writing system, not by how much data each had.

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
