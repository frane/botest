# Research artefacts

Experiments that shaped the product and are kept for the record. Nothing here ships
in the binary, and several of these scripts call commands the binary no longer has.

- `rewrite_experiments/` the rerank and rewrite tests. `build_pairs.py` and
  `rewrite_arms.py` drove the `rerank` command, which was removed after T3 showed
  that selecting on our own score is a Goodhart lever rather than an improvement.
  `repair_arms.py` is the objective repair test: with ground truth from the splice
  fixtures, an unguided rewriter already sent 99.8% of its edits into the spliced
  sentences, so the spans added nothing for a competent rewriter.
- The self-correction experiment lives in `eval/selfcorrection/`, because its
  results gate what the repository may claim.
