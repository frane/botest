# What this does not do

Every number is from a script in this repository, on frozen held-out sets, at the
threshold the product ships with. Missing measurements are named, not filled in.

## Per language

| language | open-weights caught | Claude caught | GPT caught | human flagged |
|---|---|---|---|---|
| English | 93.3% | — | 87.8% | 3.67% |
| Spanish | 91.0% | 89.3% | 90.0% | 3.50% |
| French | 90.0% | 81.2% | — | 3.50% |
| German | 89.8% | 82.0% | 89.9% | 2.67% |
| Polish | 88.5% | 82.2% | — | 2.83% |
| Portuguese | 88.0% | 82.6% | — | 3.42% |
| Italian | 87.3% | 80.8% | — | 3.92% |
| Dutch | 80.8% | 75.8% | — | 2.08% |
| Turkish | 86.3% | 81.8% | — | 4.00% |

2-4% false positives. The paid cloud tier publishes under 1%, self-reported.

## Model families

| family | held-out docs | languages | result |
|---|---|---|---|
| open-weights (16) | ~3,000 | 9 | the baseline above |
| Claude | 1,015 | 8 | 5-9 points worse than open-weights |
| GPT | 518 | 6 | same as open-weights |
| Grok | 168 | 6 partial | **not measured** |
| Mistral | 27 | 1 | **not measured** |
| Gemini | 4 | — | **not measured** |

Training is 24,374 Claude documents, 1,207 GPT, 168 Grok, 52 Gemini, 27 Mistral. The two
families measured differ from each other, so the three unmeasured ones are not implied.

One known miss: a Claude-written German enquiry email, simple for a non-native reader,
scores **0.00**. Generated casual text is caught at 99.7-100%, so it is not typical — but
the tool gives no warning on it.

## Every generated document here is a model answering our prompt

78,621 generated documents, and not one is a model doing a real person's specific errand
with their own content. Each came from an instruction this project wrote - "rewrite this
passage", "write an email about {topic}" - so all of it is the model's unconstrained
voice on a subject nobody needed.

It shows. On German correspondence, round 12 separates the two sides perfectly:

| | documents | |
|---|---|---|
| Claude emails it trained on | 873 | **100% caught**, median 0.9992 |
| human emails | 150 | **0% flagged**, median 0.0002 |

A real Claude-written German enquiry - a specific contractor, a named part, a phone
number, seven questions the sender actually needed answered - scores **0.00022**. That is
below *every* human email in that set and above none of the 873 generated ones.

So the model learned "a model writing a generic email" extremely well, and that is not
the thing people paste. The 100% above is close to worthless as evidence that this tool
handles email.

This is structural, not a shortage of data: any prompt we write produces the
unconstrained voice again. It is the clearest known limit of the detector and there is no
measurement of how wide it is, because building one needs generated text that was written
for a real purpose rather than for us.

## Length

| words | judged correctly |
|---|---|
| under 30 | refused |
| 30-50 | 85% |
| 50-75 | 93% |
| 75-100 | 96% |
| 100-500 | 97% |
| over 500 | ~100% |

Casual register (chat, posts, comments, median ~50 words): **16-24% refused** for being
under the floor. Of the rest, 0.00% of human text flagged, 99.7-100% of generated text
caught, nine languages. Best result in this file.

## Sentence marks

| measured on | sentence AUROC |
|---|---|
| a passage spliced in from elsewhere | 0.997 |
| a model's rewrite of this document's own sentences | **0.610** |

0.5 is a coin flip. The 0.997 was published as evidence of localisation and was wrong:
those fixtures share a median 2% of content words with the host, so the detector notices
the subject changed, not the writing. Mark the top 10% of sentences and ~45% of marks are
right, against 30% at random. `training/build_ontopic_splice.py`.

## Not supported

Japanese 0.909, Chinese 0.864, Russian 0.792 document AUROC against a 0.93 bar.
Indonesian built, not shipped. All four return a refusal naming the language.

Split is by writing system, not data volume, and not one cause: Japanese moved **0.000**
when a round added thirteen languages of register data, Russian **+0.101**. Cyrillic looks
data-limited; CJK looks like a tokeniser problem.

## The model is small

mmBERT-small: 22 layers, hidden 384, 256,000-token vocabulary. Nine languages share one
small capacity — adding register data in one round cost Italian 0.013 and Polish 0.017
document AUROC while others improved.

mmBERT-base is future work: $85-110 of GPU against a 200 EUR budget.

Download **281 MB**, ~73% of it the embedding table. Vocabulary trimming does not work
(BPE merges are ordered, the vocabulary is their closure). Weights ship at float16: half
the size, maximum score difference 0.001.

## Never measured

- AI-drafted text a person then edited. The blank cell in the provenance matrix.
- Grok, Gemini, Mistral.
- Any language beyond the thirteen built. No Korean, no Arabic.
- Whether the length curve differs by language. It is pooled.

## Corrections

- **Recall before 2026-11-04 was measured at a threshold the product does not use.** The
  evaluator reported recall at a 5%-false-positive point; the shipped calibration flagged
  at 0.900 for German against the 0.009 quoted. Actual operating point: **0.08-1.2% false
  positives against a published 5% bar**, costing 3-21 points of recall. Refitted in
  `calibration_refit.json`.
- **A threshold cannot be fitted on any convenient human text.** Fitting English on the
  validation split put held-out false positives at **18.92%** — that split is legal and
  encyclopaedia prose, the English gate is Stack Exchange, arXiv abstracts and essay-mill
  essays, no shared source. Fitted on the gate's own registers
  (`training/build_calibration_pool.py`): 3.67%, and under one point of gain. English was
  already right; the other eight were not.
- **Non-English false positives before 2026-10-22 were roughly half the truth.** 35-60% of
  each held-out set had been in training. On those rows false positives ran 0.00-0.29%
  against 0.95-4.10% on the rest. AUROC barely moved (0.001-0.002). Fixed in
  `make_joint.py`.
- **Scores were rounded to three decimals before anyone could read them.** The product
  decided at full precision; every measurement used the rounded value. 1,075 of 1,200
  German human documents printed as exactly 0.002; 28% of Dutch as exactly 0.003, which was
  also Dutch's threshold. One Dutch false-positive rate read 5.0% on one pool and 33.6% on
  another for this reason alone. Fixed in `lib.rs`.
- **Gate numbers before 2026-10-09 were taken at Q8_0 while the product runs f32.** Median
  drift 0.000, maximum 0.104, consistently hot. English false positives 4.9% at Q8_0, 4.0%
  at f32.
- **Four languages were scored that this file said were refused.** The CLI refuses what is
  marked uncalibrated; everything was marked calibrated. Japanese, Chinese, Russian and
  Indonesian got numbers. Fixed by an explicit ship list in `stage.py`.
