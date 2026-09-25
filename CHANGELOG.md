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
