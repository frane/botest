# Changelog

## Unreleased

- A three-colour grade for the whole text and for passages, in all nine languages: none
  (human, touched or lightly edited), orange (polished: a model reworked 20% or more of the
  words) and red (generated). The report gains `doc.grade_score` (the head's mean expected
  level, 0-3, unsquashed), `doc.grade`, `doc.ai_share` and `doc.polished_share` (words in
  red and orange passages), and `passages[]`: runs of three to five sentences inside a
  paragraph, each scored on its own, with byte offsets and a grade. Cuts are fitted per
  language on half of held-out groups (`eval/levels/fit_colours.py`, at most 3% of human
  rows coloured) and apply to `v1-r12-refit` only (`calibration/grade-r12.json`). Held
  out: whole texts are right 66-77% balanced over the three colours against 33% chance,
  generated text red 76-92%, polished caught 27-69% (English lowest), human or lightly
  edited coloured 2.4-6.9%. On held-out texts with a generated run inside a human text or
  the reverse (`eval/levels/build_mixed.py`), 67% of generated passages get a colour and
  3.5-4.2% of human ones do; the AI share reads low (21% shown where 34% is true). A text
  is never graded cleaner than its passages (red when red passages hold half its words):
  red on texts 75% or more generated rose from 56% to 77% (`eval/levels/text_check.py`).
  Grading passages from the full-document pass instead was measured and rejected: it
  matches a whole-text verdict but separates generated from human passages worse (AUROC
  0.83 against 0.90 scored alone) and colours half the human passages inside generated
  text. Light edits stay uncoloured: the model reads them as human. Test sets are rebuilt
  from the held-out splits by `eval/levels/build_fixture.py` and `build_mixed.py` (fixed
  seeds) and are not committed.
- Round 15 trained on passages instead of sentences (same-subject generated passages of 2-8 sentences, and short single-label crops) and missed its main bar: sliding-window passage marking 0.862 against round 12's 0.865, needing 0.90. Round 12 keeps shipping; the record is `eval/PREREGISTERED_R15.md`, the measurements `eval/chunk/`, the fixture is rebuilt by `eval/chunk/build_mirror.py`.

- Rounds 13 and 14 tried to make sentence marking follow co-written text: round 13 with
  same-topic training splices, round 14 with mmBERT-base on round 12's data. Neither moved
  localisation (`eval/PREREGISTERED_R13.md`, `eval/PREREGISTERED_R14.md`); round 12 keeps
  shipping. Marking finds model-written passages (0.85 on same-topic inserted passages), not
  light polishing of single sentences. `train.py --max-hours` stops and saves before a job
  timeout; `launch_round.sh` passes `BOTEST_BASE`.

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
