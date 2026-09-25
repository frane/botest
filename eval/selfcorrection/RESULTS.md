# T3: self-correction with the detector in the loop

Pre-registered in the channel before generation: tasks, arms, both frozen detectors,
and the bars P1 to P4. Nothing below was chosen after seeing a number.

Arms, 120 test tasks per domain, two generator tracks (a frontier model through the
local CLI, DeepSeek V4.1 Flash through the router):
A0 one-pass baseline, A1 span rewrite (negative control), A2 plan-level rewrite from
content points with three human exemplars and no detector, A3 A2 plus best-of-8 per
attempt selected by our margin, up to 3 iterations, stopping below the 90th
percentile of human texts in that domain. H is the real pre-2022 human answer.

## Verdict

P1, does our detector add value: FAILS. The A3 against A2 contrast moves the
independent detectors by at most 2 pp in either direction, against a bar of 15 pp
with p < 0.05, in all four domain and track combinations.

P4, distribution: FAILS. Style AUROC at n = 10 is 1.000 for every arm. Ten texts
from any arm are perfectly separable from ten human texts.

Meanwhile our own score fell hard in the same runs: 0.573 to 0.322 on arXiv with the
frontier track, 0.886 to 0.718 with the open track. A score that moves this much
while two independent detectors do not move at all is the Goodhart pattern the plan
was built to catch. Best-of-8 against our margin optimises our margin.

P2 and P3 were not reached: they need human raters and a quality rubric, and there
is nothing to rate until an arm passes P1.

By the decision rule agreed beforehand: P1 fails, so the lever is context and
fine-tuning, and our detector is at best a stop criterion, never a rewriting guide.

## A detector caveat worth stating

On Stack Exchange answers Binoculars scores AUROC 0.245 to 0.447, below chance: its
perplexity ratio inverts on short technical Q&A, where human answers carry code-like
and formulaic text. Its 0.000 TPR there is not evidence that the arms are
human-like; it means the detector does not work in that domain, and the style
detector carries the domain alone.


### d1, style_logit (threshold 2.629 at 5% FPR on 120 human texts)

| track | arm | n | TPR@5%FPR | AUROC vs human | our score (mean) |
|---|---|---|---|---|---|
| frontier | A0 | 120 | 0.575 | 0.951 | 0.722 |
| frontier | A1 | 120 | 0.575 | 0.953 | 0.712 |
| frontier | A2 | 120 | 0.567 | 0.947 | 0.720 |
| frontier | A3 | 75 | 0.547 | 0.951 | 0.440 |
| open | A0 | 120 | 0.308 | 0.892 | 0.827 |
| open | A1 | 120 | 0.358 | 0.916 | 0.818 |
| open | A2 | 120 | 0.308 | 0.892 | 0.846 |
| open | A3 | 120 | 0.317 | 0.892 | 0.817 |

P1 contrast, frontier: A2 0.567 -> A3 0.547, drop 2.0 pp, McNemar p 0.3593 (bar: drop >= 15 pp and p < 0.05)

P1 contrast, open: A2 0.308 -> A3 0.317, drop -0.8 pp, McNemar p 1.0000 (bar: drop >= 15 pp and p < 0.05)

### d1, binoculars (threshold 0.842 at 5% FPR on 120 human texts)

| track | arm | n | TPR@5%FPR | AUROC vs human | our score (mean) |
|---|---|---|---|---|---|
| frontier | A0 | 120 | 0.000 | 0.447 | 0.722 |
| frontier | A1 | 120 | 0.000 | 0.434 | 0.712 |
| frontier | A2 | 120 | 0.000 | 0.390 | 0.720 |
| frontier | A3 | 75 | 0.000 | 0.364 | 0.440 |
| open | A0 | 120 | 0.000 | 0.245 | 0.827 |
| open | A1 | 120 | 0.000 | 0.233 | 0.818 |
| open | A2 | 120 | 0.000 | 0.265 | 0.846 |
| open | A3 | 120 | 0.000 | 0.281 | 0.817 |

P1 contrast, frontier: A2 0.000 -> A3 0.000, drop 0.0 pp, McNemar p n/a (bar: drop >= 15 pp and p < 0.05)

P1 contrast, open: A2 0.000 -> A3 0.000, drop 0.0 pp, McNemar p n/a (bar: drop >= 15 pp and p < 0.05)

| track | arm | style AUROC n=1 | n=5 | n=10 (bar <= 0.90) |
|---|---|---|---|---|
| frontier | A0 | 0.947 | 1.000 | 1.000 |
| frontier | A1 | 0.952 | 1.000 | 1.000 |
| frontier | A2 | 0.944 | 1.000 | 1.000 |
| frontier | A3 | 0.951 | 1.000 | 1.000 |
| open | A0 | 0.893 | 0.999 | 1.000 |
| open | A1 | 0.912 | 1.000 | 1.000 |
| open | A2 | 0.897 | 0.999 | 1.000 |
| open | A3 | 0.895 | 0.999 | 1.000 |

### d2, style_logit (threshold 1.516 at 5% FPR on 120 human texts)

| track | arm | n | TPR@5%FPR | AUROC vs human | our score (mean) |
|---|---|---|---|---|---|
| frontier | A0 | 120 | 0.533 | 0.916 | 0.573 |
| frontier | A1 | 120 | 0.525 | 0.910 | 0.482 |
| frontier | A2 | 120 | 0.483 | 0.899 | 0.488 |
| frontier | A3 | 120 | 0.467 | 0.893 | 0.322 |
| open | A0 | 120 | 0.417 | 0.882 | 0.886 |
| open | A1 | 120 | 0.292 | 0.822 | 0.886 |
| open | A2 | 120 | 0.550 | 0.893 | 0.772 |
| open | A3 | 120 | 0.542 | 0.910 | 0.718 |

P1 contrast, frontier: A2 0.483 -> A3 0.467, drop 1.7 pp, McNemar p 0.8388 (bar: drop >= 15 pp and p < 0.05)

P1 contrast, open: A2 0.550 -> A3 0.542, drop 0.8 pp, McNemar p 1.0000 (bar: drop >= 15 pp and p < 0.05)

### d2, binoculars (threshold 0.935 at 5% FPR on 120 human texts)

| track | arm | n | TPR@5%FPR | AUROC vs human | our score (mean) |
|---|---|---|---|---|---|
| frontier | A0 | 120 | 0.233 | 0.734 | 0.573 |
| frontier | A1 | 120 | 0.133 | 0.615 | 0.482 |
| frontier | A2 | 120 | 0.233 | 0.688 | 0.488 |
| frontier | A3 | 120 | 0.233 | 0.713 | 0.322 |
| open | A0 | 120 | 0.267 | 0.722 | 0.886 |
| open | A1 | 120 | 0.058 | 0.466 | 0.886 |
| open | A2 | 120 | 0.217 | 0.655 | 0.772 |
| open | A3 | 120 | 0.233 | 0.655 | 0.718 |

P1 contrast, frontier: A2 0.233 -> A3 0.233, drop 0.0 pp, McNemar p 1.0000 (bar: drop >= 15 pp and p < 0.05)

P1 contrast, open: A2 0.217 -> A3 0.233, drop -1.7 pp, McNemar p 0.7905 (bar: drop >= 15 pp and p < 0.05)

| track | arm | style AUROC n=1 | n=5 | n=10 (bar <= 0.90) |
|---|---|---|---|---|
| frontier | A0 | 0.911 | 1.000 | 1.000 |
| frontier | A1 | 0.901 | 1.000 | 1.000 |
| frontier | A2 | 0.902 | 0.999 | 1.000 |
| frontier | A3 | 0.888 | 0.999 | 1.000 |
| open | A0 | 0.875 | 0.998 | 1.000 |
| open | A1 | 0.819 | 0.983 | 0.999 |
| open | A2 | 0.886 | 0.998 | 1.000 |
| open | A3 | 0.906 | 0.999 | 1.000 |
