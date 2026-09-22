# Scoring

This file is the definition. The code in `crates/bloat-clearing-core/src/lib.rs` (`Engine::fuse`) implements it, and a change to one without the other is a bug.

All scores lie in [0, 1]. Higher means more generic.

## Inputs

For one document the core has:

- sentences s with byte ranges and word counts n_s, from the feature layer's segmentation;
- feature hits h, each with a byte range and a weight w_h taken from `[weights]` in the language's rules;
- when the model runs, tokens t with byte ranges and a logit z_t, from the `Scorer`;
- a calibration entry for the language: temperature T, model weight λ, level thresholds, and the fusion constants γ and the model word minimum.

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

P = Σ n_s·S_s / Σ n_s over the paragraph's sentences (length-weighted mean, n_s at least 1).

## Document score

With M = Σ n_s·S_s / Σ n_s over all sentences, and W = the mean of the top ⌈N/10⌉ sentence scores (N sentences, at least one):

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

## Confidence

`doc.confidence` is a heuristic and not a probability:

c = √min(1, words/150) × (1 if the model ran, else 0.6) × (1 if the language is calibrated, else 0.8)

It says how much evidence stands behind the level. Slice 2 replaces it with a value derived from the fitted calibration.

## Spans

`spans` lists every sentence that has at least one feature hit or a level above clean, in document order. `summary.worst_spans` holds the indices of up to three spans with the highest scores. `summary.top_signals` lists signal families ordered by hit count.

## Rerank

For candidate i with document score D_i and optional caller quality q_i in [0, 1], and weight w:

combined_i = (1 − w)(1 − D_i) + w·q_i

Candidates that clear `min_quality` rank first, then by higher `combined`, then lower D, then input order.
