# Round 13, pre-registered 2026-11-16

Written before the data was rebuilt and before any job was launched. Nothing below is
adjusted after the numbers are known. Round 9's record is in `PREREGISTERED_R9.md` and
round 11's in `PREREGISTERED_R11.md`.

## What this round changes, and why

One thing: where the sentence-level supervision comes from.

`botest_training.mixed` builds the spliced documents that carry character `ai_spans`, and
those spans are the only sentence-level labels in training - every other record gives the
head its document's label. It picks what to splice in with

    pool = by_domain.get(h["domain"]) or gen
    gs = sentences(rng.choice(pool)["text"])

`domain` is `wikipedia` or `literary`, not a subject. So the inserted sentences are about
something else, and a German training document ends up with the distance from Leipzig to
Naples inside a biography of Leibniz. The head was taught that a generated sentence is one
that changes the subject.

Measured consequence, on the shipped r12 weights: localisation AUROC 0.95+ on the splice
fixtures built the same way, and **0.629** on `fixtures/splice_ontopic`, where the subject
never changes. On that set the generated and human sentence score distributions overlap
almost completely - medians 0.00867 and 0.00712 over 945 and 2,229 sentences. Re-aggregating
the token logits does not recover it (mean 0.628, max 0.634, top-3 0.633, share-positive
0.529 against 0.629 for the shipped aggregation), which is what rules out a scoring-side
fix and points at the data.

Round 13 rebalances the three sentence sources per language:

| source | r12 limit | r13 limit | what it teaches |
|---|---|---|---|
| `mixed/spliced.jsonl` | 8000 | 1000 | the subject changed |
| `mixed/spliced_rev.jsonl` | 8000 | 600 | the subject changed, other direction |
| `mixed/ontopic.jsonl` | absent | 8000 (capped by supply, 706-1448 a language) | the writing changed |

`ontopic` is built by `botest_training.mixed_ontopic` from aligned rewrite pairs: a model
was handed a human document and rewrote it, so substituting a run of its rewrite back into
the original gives a document where provenance changes mid-paragraph and the subject, the
facts and the order do not. 8,798 documents across the nine languages, built from data
already paid for. Verified disjoint from `fixtures/splice_ontopic`: no shared group and no
shared text signature.

Nothing else moves. Same weights origin, same corpora, same generators, same prompts.

## Bars

Pass requires all four.

1. **Localisation AUROC on `fixtures/splice_ontopic` > 0.85.** This is the bar the round
   exists for. r12 measures 0.629 (English, 945 generated / 2,229 human sentences).
2. **Document AUROC does not fall below 0.93 in any language**, the standing gate. r12 runs
   0.952 (nl) to 0.987 (en); a round that buys sentences by losing documents is not a win.
3. **Worst dated domain false positives <= 5% per language**, the standing gate, unchanged.
4. **Localisation AUROC on the existing `fixtures/splice` does not fall below 0.85.**
   The easy fixture measures topic shift, which is a real signal; this round reduces that
   training data and must not destroy the ability.

## What counts as a failure, written now

- Bar 1 missed: the data was not the cause, or not the whole cause. Publish the number,
  keep r12 shipping, and do not re-cut the mix to chase it.
- Bar 1 met, bar 2 missed: the trade is real and the decision is the owner's, not a
  silent substitution.
- Any bar met only after changing the mix and re-running: that is fitting to the test and
  the result does not count. One run against this register.

## Cost

`a100-large` at $2.50/hour, billed per minute. Round 9's 219k steps took about 7h40 at ~8
steps a second; this round rebalances rather than enlarges the corpus. Expected ~$20,
hard ceiling $25 via the launcher's timeout. Approved by the owner on 2026-11-16 at that
ceiling. No generation spend: the on-topic corpus is built from existing rewrites.

## Reproduce

    uv run python training/make_lang_configs.py
    uv run python -m botest_training.mixed_ontopic --data runs/v1/lang/<L>/data/train.jsonl \
        --lang <L> --out runs/v1/lang/<L>/mixed/ontopic.jsonl --per-pair 4
    uv run python -m botest_training.build configs/lang/<L>.yaml
    hf_jobs/launch_round.sh r13 a100-large
