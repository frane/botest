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
- Inference-time normalisation: NFKC, invisible format characters, confusables
  folded to Latin, odd spacing collapsed, with offsets mapped back so spans still
  point into the caller's text.
