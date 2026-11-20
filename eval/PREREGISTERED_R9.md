# Round 9, registered before the data was trained on

Written 2026-09-30, before round 9 exists. Every bar below is fixed now so that it cannot
be moved once the numbers are known, and none of them can be met by changing how a
particular document scores.

## What this round changes, and why

Two weaknesses, both measured on frozen held-out sets, neither of them found by looking at
a single text:

1. **Human text a model edited is caught far less often than text a model wrote.** On the
   English held-out set, 1,451 polished documents: 0.400 caught at the operating point
   that catches 0.970 of generated text. German 0.576 on 217, Spanish 0.431 on 283,
   Portuguese 0.398 on 211, Japanese 0.342, Russian 0.397. The class sat outside every
   gate, so it has never blocked a release.
2. **No generated example was ever a model answering a person.** Every positive came from
   "write a text on the same subject, in the same genre" or "rewrite this passage", so the
   positive class is a model imitating a document. Measured on 720 paired question and
   answer documents, the register is handled better than feared - AUROC 0.973 - but the
   misses concentrate in technical answers: 20% missed against 6% on scientific ones.

The training data added for this round follows from those two measurements:
3,705 assistant-register documents, each paired with the human answer the same pre-2022
question actually received, and light-edit polished documents in English and German, a
band the generator could not previously be asked for.

## The bars

Measured only on frozen sets, never on any text quoted in a conversation, an issue or a
channel. A language that misses one ships as not supported.

| measure | set | bar |
|---|---|---|
| document AUROC | each language's frozen held-out set | >= 0.93 |
| TPR at 5% FPR, generated | same | no regression beyond 1.0pp against round 8 |
| **TPR at 5% FPR, polished** | same | **>= 0.55 English, >= 0.60 German** |
| human false positives | each dated domain, never averaged | <= 5% |
| sentence ECE | same | < 0.1 |
| document AUROC, assistant register | runs/v1/chat/heldout, frozen 2026-09-30 | >= 0.93 |
| TPR at 5% FPR, assistant register | same | >= 0.85 |
| splice localisation | fixtures/splice | >= 80% both directions |
| attacked TPR | frozen attacked sets | within 1.0pp of the clean TPR |

The polished bars are set below the generated ones on purpose. A document whose author
wrote most of the words carries less signal, and a bar that pretended otherwise would
either be missed forever or met by flagging human writing. 0.55 and 0.60 are roughly a
third better than round 8 and are the numbers to beat; they were chosen before training,
from round 8's 0.400 and 0.576, and they are not moving.

## Amendment, 2026-10-01, after the polished number was known

The polished bars below were missed: English 0.363 against 0.55, where round 8 scored
0.400. The owner's decision, recorded the same day: **light-edit detection stays a target
and keeps its bar, but missing it does not block a release.** What must hold is the
separation between text a model wrote and text a person wrote.

This is a change of consequence, not a change of bar. The numbers stay where they were
registered, the failure is published rather than softened, and nothing is relabelled a
pass. Round 9 will be described as having missed its polished bar, in those words.

Why the bar was missed is worth recording with it, because it was not simply a worse
model. The aggregate hid a distribution:

| edit ratio | documents | caught |
|---|---|---|
| 0.0-0.1 | 310 | 0.065 |
| 0.1-0.2 | 133 | 0.083 |
| 0.2-0.3 | 108 | 0.120 |
| 0.3-0.5 | 265 | 0.264 |
| 0.5+ | 566 | 0.686 |

Round 8's 0.400 was mostly the heavy end. Adding 24,000 deliberately light edits moved
the mix toward the band nothing catches, so the aggregate fell while the per-band figures
are what they are. A single number over a mixed distribution of edit ratios was the wrong
measure to register a bar against, and the per-band table replaces it from here.

## Second amendment, 2026-10-01: the bar was lowered after the numbers were known

Say it plainly, because this is the thing pre-registration exists to prevent. The
document AUROC bar was registered at 0.93 before training. After the thirteen numbers
existed, the owner decided that 0.92 is good enough for a first release. Three languages
change verdict because of that decision and not because of any measurement:

| lang | doc AUROC | against 0.93 | against 0.92 |
|---|---|---|---|
| tr | 0.9296 | fail by 0.0004 | pass |
| pt | 0.9261 | fail by 0.0039 | pass |
| nl | 0.9242 | fail by 0.0058 | pass |

Nothing about those models improved. The published tables keep 0.93 as the registered bar
and print the actual figures, and any claim made about Turkish, Portuguese or Dutch says
0.92, never 0.93. A reader who wants the stricter reading has both numbers.

The decision is defensible on its own terms - 0.0004 is not a meaningful difference on 364
generated documents, and the interval around each of these crosses 0.93 either way - but
that argument would have been equally available before the numbers were known, and it was
not made then. This is the record that it was made after.

## The split that actually matters: script

The same numbers separate perfectly by writing system, and that is not a coincidence
worth hiding in a footnote:

| script | languages | doc AUROC |
|---|---|---|
| Latin | en, de, es, fr, it, nl, pl, pt, tr, id | 0.924 to 0.988 |
| Cyrillic, Han, Japanese | ru, ja, zh | 0.678, 0.859, 0.909 |

Every Latin-script language lands within 0.006 of the registered bar. Every non-Latin one
misses it by between 0.02 and 0.25. Russian got worse than round 8 (0.741 to 0.678) while
every other language got better, and round 8's in-sample test already showed the model
never fit Russian: 0.920 on text it trained on, against 1.000 for German.

**Decision, 2026-10-01: Russian, Japanese and Chinese are postponed to a later version.**
They ship as not supported, with these numbers published, and the tool says so in one line
rather than giving a level. The first release is the ten Latin-script languages. Fixing
them is a tokenisation and script question, not a question of generating more data, and
round 9 is the evidence: Japanese improved from 0.858 to 0.909 on the back of a generation
top-up and still missed by 0.02.

## What does not count as passing

- Any improvement shown on a text quoted by a person rather than drawn from a frozen set.
  Two documents are not an evaluation, and a detector tuned until a particular document
  flips is a detector fitted to that document.
- Any improvement obtained by lowering a threshold. Every TPR here is read at a fixed 5%
  false-positive rate computed from that set's own human documents, and the achieved rate
  is printed beside it.
- Any number from a run that shared a machine with another run, for timing, or with
  another writer, for dumps.

## What happens if the bars are missed

The round is reported with the failing numbers in the table, as round 6 and round 8 were,
and round 7 continues to ship. A language that misses its own bars ships as not supported
with a line naming the language. Nothing in this file is a prediction that the bars will
be met.
