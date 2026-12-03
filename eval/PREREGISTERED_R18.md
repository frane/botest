# Round 18, pre-registered: everyday email, from both sides

Written 2026-12-01, before any data is built or any job is launched.

## Why

The training corpus holds no email at all, human or generated. Measured on everyday
messages (`eval/realuse/`, test-only, never trained on):

* **Human email is coloured too often.** 1,305 held-out pre-2022 human emails
  (`fixtures/realuse/human_email.jsonl`: Enron sent mail for English, the localized Ubuntu
  lists for the other eight languages): coloured round 12 7%, round 17 6%, against the 3%
  the colour cuts are fitted for. Worst: round 12 German 15%, Dutch 11%; round 17 Enron 13%,
  German and Dutch 9%.
* **Generated email is missed when it is short or plain.** Round 17 catch rate on
  `fixtures/realuse/gen.jsonl` (637 messages from a brief): 78%; short 64%, simple 69%,
  colleague 49%, Turkish 51%, Polish 65%, GPT 67%. From notes (`notes.jsonl`, 324): 91%.
  Replies in a thread (`thread.jsonl`, 214, Opus 5.5 and Fable): 94%.
* **The owner's own AI-written emails, unedited, from a long chat:** round 12 missed 3 of 4,
  round 17 coloured 3 of 4 but two only barely. n=4: reported, not a bar.

## Change

Round 17's corpus (`runs/v1/lang/joint17`), with email added on both sides:

1. **Human email, train split only.** From `training/runs/email/human_email_train.jsonl`
   (`eval/realuse/human_email.py`; split by mailbox or thread, so no mailbox or thread is on
   both sides of the 80/20 split): English 3,000 (Enron and ubuntu-users), German, Spanish,
   French, Italian, Dutch and Portuguese 1,500 each, Polish all 671, Turkish all 299. 12,970
   rows, domain `email`, label human. Line wrapping and double spaces are undone so layout is
   not a cue.
2. **Generated email mirroring each of those rows**, so the register is not a shortcut for
   human (the lesson of round 16). One generated text per human email, 12,970 in total:
   * half `mirror` (label ai): a new email on the same matter and of similar length;
   * half `polish` (label polished): the human email revised by a model, at light, medium
     and heavy intensity in equal thirds, token labels from the diff as before.
   Prompts ask for an everyday email or message with one of the instructions that slip
   through today: short, simple, casual, plain, a reply, written from notes. New prompt
   section `email` in `configs/prompts`. **Frontier share:** 1,800 on the local
   subscriptions, 900 `claude:sonnet` / `claude:opus` and 900 `codex:gpt-5.6-terra`, spread
   over all nine languages. The other 11,170 come from the open models in
   `configs/hf_models.txt` through the HF router.
3. **The top cell kept at round 17's size.** English human would grow to 67,835; 3,000
   English human rows are removed at random (seed 18) from `forum` and `legal` as in round
   17. Every other added row goes to a cell below the top, so the step count does not
   change and no cell is repeated more than in round 17.

None of the realuse test sets, their prompts or their scenarios are used to build training
data. The same exclusion as `hf_jobs/make_joint16.py` against every held-out, calibration,
validation, test and fixture text, plus every text in `fixtures/realuse/` and
`human_email_heldout.jsonl`.

Same recipe otherwise: mmBERT-small, 2 epochs, batch 32, max length 512. Colour cuts
refitted with `fit_colours.py` at the default 3% allowance on the existing calibration pool;
email is not added to the calibration pool, so the cuts cannot be tuned to the email bars.

## Bars (held-out, the sets above, round 18 at its own refitted cuts)

1. **Human email:** `human_email.jsonl` coloured at most 3% overall, and at most 5% in
   every language (n=105-150 a language).
2. **Generated email caught:** `gen.jsonl` at least 85%, with no instruction, scenario or
   language below 70%; `notes.jsonl` at least 93%; `thread.jsonl` at least 95%.
3. **No regression elsewhere against round 17,** with round 17's own bars 1-4 rerun by the
   same scripts: English whole texts (human or lightly edited coloured at most 5.7%, polished
   caught at least 60%), English held-out human above 2.0 (essays at most 3%, abstracts at
   most 2%, forum at most 1%), every language within 2 points of round 17 on whole-text right
   and 3 on generated red, passage separation at least 0.88, every `gates_langs.sh` gate.
4. **Frontier families** (`gates_families.sh`): all documents pooled not below round 17.

Round 18 is recommended to replace round 12 if all four hold. If bars 1 and 2 hold and 3 or
4 misses by little, the result goes to the owner with the numbers. The owner decides either
way. The owner's four emails and a fresh set of email drafts are reported beside the bars.

## Cost

* Open-model generation: 11,170 short texts through the HF router. Round 17's open essays
  cost $1.09 for 1,413; emails are shorter, so about $8 estimated. `gen.py` prints its own
  estimate before running; cap `--max-usd 12`.
* Frontier generation: 1,800 calls on the subscriptions (900 Claude, 900 Codex), no dollar
  cost, about two days at the pace used in round 17.
* Training: the same 52 cells with a top cell of 64,835, so 210,713 optimiser steps as in
  round 17: about 8.1 hours on `a100-large` ($2.50/h), about $21. `--max-hours 8.8`.
* Scoring the bars: local, no cost.
* Hard ceiling for the round: $35, and 900 + 900 subscription calls.

## Run

Approved by the owner on 2026-12-01 ("go").
Generation 2026-12-01 15:30-21:54. Open models: 9,317 kept of 11,170 jobs, about $6 (cap
$12). Subscriptions: Codex hit its usage limit about 16:00 and again about 20:50, so a
top-up pass ran after the reset; 1,429 frontier rows in the corpus (Claude about 980, Codex
about 450) rather than 1,800, none from Codex in Polish, Portuguese or Turkish. About 100
human emails were stored in the wrong charset ("napisaĹ(a)"); they were repaired
(`eval/realuse/mojibake.py`), 6 that could not be were dropped, and 32 polished rows built on
a broken original were dropped. The held-out `human_email.jsonl` got the same repair (1,304
rows). Corpus `runs/v1/lang/joint18`: 645,188 rows, 52 cells, 210,713 steps. Training
launched 2026-12-01 22:03 on a100-large, job `6b0f36176c5d61fff193fff4`.

## Result

Measured 2026-12-02 on round 18 at float16 with its own calibration (`v1-r18`) and colour
cuts refitted on half 0 of `fixtures/levels` (`crates/botest-core/calibration/grade-r18.json`).
Rounds 12, 17 and 18 scored by the same binary (`eval/realuse/score.py`). Training: 210,713
steps on a100-large, about 7.5 h.

**Bar 1 - missed.** Human email coloured: r18 3% overall (r12 7%, r17 7%), red 0%. Per
language at most 5%: de 1, es 3, fr 3, it 2, pl 0, pt 4, tr 3 held; **en 7%** and **nl 7%**
missed (n=150 each).

**Bar 2 - missed, all three sets.** Caught (r12 / r17 / r18): `gen` 77 / 78 / **76** (bar 85),
`notes` 91 / 91 / **88** (bar 93), `thread` 92 / 94 / **90** (bar 95). Red fell sharply: gen
74 to 66, notes 76 to 60, thread 85 to 57. Below 70% in `gen`: short 62, simple 67, colleague
50, school 61, Polish 51, Turkish 50, Codex 65.

The owner's four emails: r12 1 coloured, r17 3, r18 2 (the latest red; one of the two barely
orange in round 17 now human).

Bars 1 and 2 are the purpose of the round and both miss, so bars 3 and 4 were not run.
Round 18 does not replace round 12 or round 17. What it shows: adding human email moved
email towards human (false colours 7% to 3%) without separating generated email any better;
generated email fell from red to orange or uncoloured instead.
