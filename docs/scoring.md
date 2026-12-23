# Scoring

This file is the definition. The code in `crates/botest-core/src/lib.rs` (`Engine::fuse`) implements it, and a change to one without the other is a bug.

Gate scores lie in [0, 1]. Higher means a stronger signal. Document and passage grades are separate; their raw mean expected levels lie in [0, 3].

## Inputs

For one document the core has:

- sentences s with byte ranges and word counts n_s, from the feature layer's segmentation;
- feature hits h, each with a byte range and a weight w_h taken from `[weights]` in the language's rules;
- when the model runs, tokens t with byte ranges and a logit z_t, from the `Scorer`;
- a calibration entry for the language: temperature T, model weight λ, level thresholds, and the fusion constants γ and the model word minimum.

## When there is no verdict

Before anything is scored the engine asks whether it may judge the text at all. It may not when

- the text's language has no fitted calibration (`languages.<lang>.calibrated` is false, or the language is absent and `default` is uncalibrated), or
- the words in sentences long enough to score (see *Fragments*) come to fewer than `fusion.min_words_for_model`, or than that language's own `min_words_for_model` when its calibration sets one.

Then `doc.score`, `doc.level` and `doc.confidence` are null, `spans` and `paragraphs` are empty, `doc.assessable` is false and `doc.reason` carries one sentence naming the reason. The same shape is returned by the CLI (JSON and text), the HTTP server and the MCP server, and `gate` fails with an input error rather than passing a text it cannot judge. A missing level is not a clean level: a language we have not calibrated gets no verdict, never a clean one.

The refusal sentence is built from the calibration file, so it names whichever languages currently pass: "Only English is supported in this version. No assessment."

## Fragments

A sentence with fewer than `MIN_SENTENCE_WORDS` (5) words, or than the language's own `min_sentence_words`, is a fragment: a heading, a list label, a signature, an interjection. The rule layer still sees the segmenter's sentences unchanged, so signals that need a fragment (`rhetorical_question_header`, `triplet`) keep firing. The scorer works on folded sentences instead: a fragment is merged into the neighbouring sentence inside the same paragraph, heading or list item, never across a unit boundary. A unit that holds nothing but a fragment keeps it, and that sentence

- gets no level and no span,
- contributes nothing to the paragraph, which is then left out of `paragraphs` entirely if it has no other sentence,
- and does not count towards the length floor above.

Both floors are counted in words as UAX #29 segments them, which makes every Han
character a word of its own. A language written without spaces between words therefore
needs a higher floor to mean the same amount of text, and sets it in its own calibration
entry rather than changing the shared default.

## Token probability

p_t = σ(z_t / T), where σ is the logistic function. T comes from the calibration file. For the placeholder, T = 1.

## Sentence scores

A token belongs to the sentence that contains the midpoint of its byte range.

- Model score: m_s = mean of p_t over the sentence's tokens. The report also carries this as `spans[].model`.
- Feature score: f_s = 1 − ∏ (1 − w_h) over all hits h whose range overlaps the sentence (noisy-OR). A paragraph-wide hit such as `sentence_length_uniformity` overlaps every sentence in the paragraph.
- Fused score: S_s = 1 − (1 − f_s)(1 − λ·m_s) when the model ran, else S_s = f_s.

λ caps what the model can do alone: with λ = 0.5 a sentence with no feature hits never scores above 0.5.

When the calibration sets `fusion.features_in_score` to false, S_s = λ·m_s while the model runs: rule hits still mark spans and explain them in `hits`, but they do not move scores. When the model is skipped, S_s = f_s either way. The placeholder calibration leaves the flag at its default, true.

## Paragraph score

P = Σ n_s·S_s / Σ n_s over the paragraph's judged sentences (length-weighted mean, n_s at least 1). A paragraph with no judged sentence is left out.

## Document score

With M = Σ n_s·S_s / Σ n_s over all judged sentences, and W = the mean of the top ⌈N/10⌉ sentence scores (N sentences, at least one):

D = clamp(M + γ·max(0, W − M), 0, 1)

γ is `fusion.worst_decile_bonus` in the calibration file (0.25 for the placeholder). The bonus keeps one bad paragraph from vanishing inside a long clean document without letting it set the whole score.

## Levels

A score x maps to a level with the language's thresholds:

| level | condition |
|---|---|
| clean | x < light |
| light | light ≤ x < moderate |
| moderate | moderate ≤ x < heavy |
| heavy | x ≥ heavy |

Placeholder thresholds: light 0.15, moderate 0.35, heavy 0.6. They are hand-set and the calibration file says `calibrated: false`.

## When the model does not run

The model is skipped, and the report says why in `notes`, when:

- no model is loaded (`--no-model`, or none installed);
- the model's manifest does not list the language (the placeholder lists `en` only);
- the document has fewer than `fusion.min_words_for_model` words (30).

In each case S_s = f_s and `doc.low_confidence` is true.

## Uncertainty

The experimental engine omits the historical length heuristic, length AUROC and equal-prior lookup. Low context and refusals remain visible. Gate scores do not estimate author probabilities.

## Spans

`spans` lists every judged sentence that has at least one feature hit or a level above clean, in document order. `summary.worst_spans` holds the indices of up to three spans with the highest scores. `summary.top_signals` lists signal families ordered by hit count.
