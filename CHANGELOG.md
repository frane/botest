# Changelog

## Unreleased

- Renamed to **botest** (formerly bloat-clearing). Crates, binary, environment
  variables (`BOTEST_*`), the model cache directory and the MCP server name all
  follow. Older commit messages and evaluation files keep the former name where it
  is part of the record.
- The tool is a detector. `rerank` was removed from the CLI, the HTTP server, the
  MCP server and the core: the self-correction experiment (eval/selfcorrection)
  showed that selecting on our own score moves our score and neither independent
  detector, so shipping it would have made this a humanizer. Spans are described as
  sentences that read as generated, never as a list to rewrite, and `gate` is a
  data-hygiene check.
- Surface attacks stopped costing anything. Typos, whitespace, synonym swaps,
  homoglyphs and invisible characters used to cost the detector 5.2 points of recall;
  after training on perturbed documents they cost 0.1. Clean recall is within half a
  point of where it was, and the attacked and clean numbers are now the same number.
  Round 6 tried this with 35% of documents perturbed and lost 1.3 points of clean
  recall, which missed its pre-registered bar; round 7 at 20% passes every bar.
- The shipped model runs in f32. Q8_0 moved round 7's scores by 0.071 against a bound
  of 0.05 even with the whole feed-forward exempted, and the only exception list that
  cleared the bound left one matrix quantised out of the whole model. How sensitive a
  trained model is to that rounding turns out to be a property of its weights, so the
  list is measured per model by `parity/choose_f32_layers.sh` and recorded.
- A language may set its own length floors. Word counting follows UAX #29, which makes
  every Han character a word, so thirty words of Chinese is one sentence rather than a
  document.
- No verdict without a calibration. A language with no fitted calibration, or a text
  with fewer than 30 words in sentences long enough to score, returns `score`, `level`
  and `confidence` as null with `assessable: false` and one sentence in `reason`, in
  the CLI, the HTTP server and the MCP server alike; `gate` refuses such a text
  instead of passing it. A missing level is not a clean level.
- Fragments are never marked on their own. A sentence under five words is folded into
  its neighbour inside the same paragraph, heading or list item for scoring; one that
  stands alone gets no level and no span. The rule layer still sees every sentence, so
  signals that depend on fragments keep firing.
- The README no longer runs through `botest gate` in CI. With the trained model it
  fails at 1.00, and so does every other document in this repository: they are written
  by a model. The only way to make them pass would be to disguise the writing, which is
  the one thing this project must not do. The gate is exercised on the fixtures instead.
- Inference-time normalisation: NFKC, invisible format characters, confusables
  folded to Latin, odd spacing collapsed, with offsets mapped back so spans still
  point into the caller's text.
