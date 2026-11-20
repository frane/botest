# Round 11, registered before the data exists

Written 2026-10-10, before any generation for this round. Numbers that appear here were
measured on round 10 or earlier; everything this round is asked to achieve is stated now
so that it cannot be adjusted once the result is known.

## Why this round exists

Four real samples were supplied by Frane. Round 10 gets three right and misses one:

| sample | round 9 | round 10 |
|---|---|---|
| German LinkedIn post, 148 words | 0.04 missed | **0.99 caught** |
| Siri/MCP explainer, 159 words | 0.79 caught | 0.66 caught |
| Doomerism article, 2,632 words | 0.55 caught | 0.56 caught |
| German enquiry to a fence contractor, 145 words | 0.00 missed | 0.00 missed |

The miss has a measured cause. That email is **59% questions**. Of 294 generated German
emails in the held-out casual set the median question density is **0%**, and exactly
0.3% of them - one document - are more than half questions. The detector has never seen
a model ask for anything, so when it meets a page of enquiry it has nothing to go on and
falls back to human, which is also the safe default because questions read as a person
wanting something.

Short sentences are not the cause and were checked: the simplest quartile of generated
German held-out documents, averaging 11.9 words per sentence, is still caught 82% of the
time against 93-95% for the longest. Simplicity costs 13 points, not everything.

The general fault behind the specific one: **every generated document in this corpus is
a model writing in its default voice.** Mode varies - mirror, polish, fresh, chat,
social, mail - but the instruction never says *how* to write. Real use is full of how:
write this simply, write it for a non-native speaker, keep it short, make it formal,
ask them these questions. The fence email was produced with "simple German for a Polish
non-native speaker", an entirely ordinary request, and it defeats the detector.

## What changes

A **style axis** sampled on top of every mode, so variance multiplies across the corpus
instead of adding one more silo. Registered now, before generation:

| style | what it asks for |
|---|---|
| `default` | no directive, as today - the control |
| `simple` | short sentences, common words |
| `nonnative` | for a reader whose second language this is |
| `enquiry` | mostly questions, asking for prices, dates, options |
| `formal` | institutional register |
| `terse` | as few words as the task allows |
| `warm` | personal, first person, informal |
| `structured` | headings or a list rather than prose |

At most half of any language's generated rows carry `default`, so the corpus cannot be
dominated by the voice it already has.

## Bars

Measured on the frozen held-out sets, per language, as always. Round 11 ships only if:

1. **No language loses more than 0.01 document AUROC against round 10 measured at f32.**
   Round 10's own figures are the comparison and are already f32, so unlike round 10 this
   is a like-for-like test from the start.
2. **Enquiry-register recall at or above 0.80**, on a new frozen enquiry held-out set
   built the same way as the casual one. There is no prior number: this register has
   never been measured, so this bar is a floor and not an improvement target.
3. **Per-domain human false positives at or under 5%**, unchanged, and this time Dutch
   has to clear it - round 10 failed at 5.067%, 76 documents of 1,500 where 75 passes.
4. **The four supplied samples are reported either way.** They are four documents and
   decide nothing, but silently dropping them once they stop flattering the round is the
   failure mode this file exists to prevent. Round 11 must state all four scores.

Italian is already below bar 1's starting point - 0.937 at f32 in round 9 against 0.924
in round 10 - so round 11 either recovers it or Italian stops shipping. Round 11 is not
permitted to recover Italian by lowering a bar, which is what round 9 did when 0.93
became 0.92 and let nl, pt and tr through.

## Not in this round, and why

- **Sentence-level marking.** Measured at 0.610 AUROC on same-topic co-written text
  against 0.997 on the old fixtures, which turned out to measure topic shifts. No amount
  of training data fixes a claim whose measurement was wrong; the product change is to
  relabel the marks honestly. See [[botest-positioning]].
- **Japanese and Chinese.** Round 10 moved them 0.000 and +0.005 on thirteen languages'
  worth of new register data. That is a tokeniser ceiling and more data is the wrong
  lever. Russian moved +0.101 on the same treatment and is a different case: Cyrillic
  looks data-limited, so it stays in the corpus even though it will not ship.
- **A larger base model.** Still the honest route to the paid tier's accuracy and still
  held until the cheap data work is exhausted.
