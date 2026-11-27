# botest

A local detector for generated text. It reads a text, marks the sentences that read
as generated, and says how sure it is. It runs on your machine: no account, no upload,
nothing stored.

It measures the text, not the person who handed it over. A text can be marked because
a model wrote it, because a model polished it, or because its author writes in the
register these models were trained to produce. The output says which sentences carry
the signal and how strong it is, and it stops there.

When it cannot judge a text it says so and gives no level at all. A language with no
fitted calibration, or a text with fewer than thirty words in full sentences, gets one
line and no marks. A missing level is never a clean one.

## Install

```sh
cargo install --path crates/botest
botest model fetch
```

`model fetch` downloads 316 MB from `fbandov/botest` on Hugging Face into
`~/.cache/botest` and checks every file against a pinned SHA-256. The repository is
pinned by commit, not by branch, and the manifest that lists the files is the same file
the scorer loads as the model's descriptor, so what was downloaded and what gets loaded
cannot disagree about which model this is. A build whose manifest names no published
repository refuses to fetch and tells you to install a local directory, rather than
quietly getting you a different detector.

The cache is `$XDG_CACHE_HOME/botest` where that is set, `%LOCALAPPDATA%\botest` on
Windows, and `~/.cache/botest` otherwise.

`botest model install <dir>` takes a directory you trained or downloaded yourself; it
verifies every file against that directory's own `model.toml` and copies it into the
cache. Without a model, `--no-model` runs the rule layer alone, which is not enough to
judge anything: it marks patterns, it does not produce a verdict.

## Use

```sh
echo "..." | botest score --lang en   # JSON, the same shape everywhere
botest report draft.md                # readable, worst sentences first
botest gate --max 0.4 corpus/*.md     # data hygiene: exit 1 above the line
botest diff before.md after.md        # edit ratio and both scores
botest serve                          # same JSON over HTTP on 127.0.0.1:8177, page at /
botest serve --public                 # bind 0.0.0.0, keep the rate limit, cap a request at 64 KB
botest mcp                            # MCP server on stdio
```

Every command takes `--lang`, `--format markdown|plain`, and `--json` where text is the
default. Exit codes are stable: 0 success, 1 gate failed, 2 bad input, 3 model missing.

`gate` is for keeping generated text out of a corpus you are building, not for judging
a person's work.

## Output

`score`, `POST /score` and the MCP `score` tool return the same JSON:

```json
{
  "model": { "name": "mmbert-botest-v1-r9", "revision": "abc32620dd4f", "quant": "f32" },
  "lang": "en",
  "doc": { "score": 0.62, "level": "moderate", "confidence": 0.81,
           "low_confidence": false, "words": 212, "assessable": true },
  "spans": [
    { "start": 120, "end": 188, "text": "...", "score": 0.83, "level": "heavy",
      "signals": ["triplet", "excess_vocab:delve"], "model": 0.88, "features": 0.4,
      "hits": [{ "start": 131, "end": 137, "text": "delves", "signal": "excess_vocab:delve", "reason": "..." }] }
  ],
  "summary": { "top_signals": ["triplet", "excess_vocab"], "worst_spans": [0, 4] },
  "calibration": { "version": "v1-r9", "calibrated": true }
}
```

A text that cannot be judged returns `score`, `level` and `confidence` as `null`, with
`assessable: false`, `calibration.calibrated: false` and one sentence in `reason`.
Offsets count bytes into the original input, including when the text had to be
normalised first. [docs/scoring.md](docs/scoring.md) defines every number in it.

## What it is measured to do

Every number here comes from a script in this repository, run on sets that were frozen
before the model was trained and never entered training. Reproduce them with:

```sh
eval/gates_langs.sh training/runs/v1/r9/model   # every language, on its own frozen set
eval/round.sh r9                                # English held-out and attacked held-out
eval/run.sh                                     # the repository fixtures, a smoke test
```

The held-out set holds twelve generator families that produced no training data,
prompts whose wording never appears in training, and human text from three domains,
each verified pre-2022 per row except the essay-mill prose, whose dates cannot be
verified ([training/DATING.md](training/DATING.md)).

| language | document AUROC | generated text caught | human text flagged |
|---|---|---|---|
| English | 0.988 | 97.7% | 4.9% |
| German | 0.965 | 90.1% | 3.3% |
| Polish | 0.944 | 87.6% | 3.7% |
| Spanish | 0.945 | 86.9% | 1.4% |
| French | 0.938 | 87.9% | 3.2% |
| Indonesian | 0.936 | 87.4% | 2.9% |
| Portuguese | 0.926 | 86.6% | 3.0% |
| Italian | 0.939 | 84.0% | 2.8% |
| Dutch | 0.924 | 83.5% | 4.0% |
| Turkish | 0.930 | 82.9% | 2.5% |

Each language is measured on its own frozen held-out set, never a shared one. "Human text
flagged" is the worst single domain whose rows can be dated before 2022, never an average
across domains, because an average hides the domain that is failing. The English figure is
its technical prose; essay-mill prose is reported separately at 12.9% and excluded from
the bar, because those rows cannot be dated and a flag on undated human text may be a true
positive ([training/DATING.md](training/DATING.md)).

Read the third column as the price of the second. One human document in twenty to one in
forty is marked. That is the deliberate operating point - at most 5% of human documents in
any dated domain - and it is why nothing here is evidence about a person.

**Japanese, Russian and Chinese are not supported in this release.** They were trained and
measured and they miss: Japanese 0.909, Chinese 0.859, Russian 0.678 against a 0.92 bar.
The split is by writing system, not by how much data each had - every Latin-script language
lands above 0.92 and every non-Latin one below - so the fix is a tokenisation question and
is deferred rather than bodged. They return one line saying the language is not assessed.

### What it does not do

Human text that a model edited rather than wrote is caught **far less often**, and the
lighter the edit the less often:

| share of words the model changed | documents | caught |
|---|---|---|
| under 10% | 310 | 6.5% |
| 10-20% | 133 | 8.3% |
| 20-30% | 108 | 12.0% |
| 30-50% | 265 | 26.4% |
| over 50% | 566 | 68.6% |

If you wrote something and ran it through a model to tidy it up, this tool will usually
say nothing. That is the most common way people use models on their own writing, and it is
the case this detector is worst at. Round 9 added 24,000 lightly edited documents to
training and the number did not move, so it is not a shortage of examples: a document whose
author wrote nine words in ten carries little to find.

### Mixed documents, and surface attacks

Two more things each language is measured on, both on its own frozen sets.

**Provenance that changes inside one document** is what the sentence-level head exists for.
Given a document part human and part generated, finding the inserted run:

| | AI passage inside human text | human passage inside AI text |
|---|---|---|
| English | 100% | 97% |
| the other nine | 96-99% | 82-92% |

For comparison, on the same sets two open detectors find it in under a third of documents
([eval/detectors/RESULTS.md](eval/detectors/RESULTS.md)), which is near what picking a run
at random would give. That gap is architectural, not a matter of training data.

**Surface attacks** - typos, whitespace changes, synonym swaps, homoglyph substitution and
invisible characters - used to cost 5.2 points of recall. They now cost nothing measurable:
across nine languages the change between clean and attacked is between -0.6 and +0.8
points, and human text stays inside the 5% bar on the attacked sets too. Outside English a
row covers four of the five attack types, because the synonym list is 33 English pairs and
never fires elsewhere. [eval/ATTACKED.md](eval/ATTACKED.md) has it per attack and per
language.

Read that second column with one thing in mind: 11.5% of the attacked documents come out
byte-identical to their originals, and not evenly. Of the documents whose only attack is a
synonym swap, 80% are unchanged, because that word list is 33 English pairs - too small to
be an attack. Typos, whitespace, homoglyphs and invisible characters do land, on about
5,600 documents. `eval/tpr_at_fpr.py` reports the rate per attack type for that reason, and
`training/make_attacked_heldout.py` prints how many documents each attack left untouched.

[eval/HELDOUT.md](eval/HELDOUT.md) carries the full tables, including what each number
does not say. [eval/ATTACKED.md](eval/ATTACKED.md) measures the same model against
typos, homoglyphs, invisible characters and synonym swaps.

Two open detectors, named by method and Hugging Face path, run over the same set with
the same measures in [eval/detectors/RESULTS.md](eval/detectors/RESULTS.md). The
document numbers there are on a set built for this project and should be read that way.
The sentence numbers are the reason this project trains a token head: inside a document
where the provenance changes part way through, both open detectors point at the
inserted run in under a third of documents, which is near chance.

## Speed and size

On an M-series laptop, scoring 200 held-out documents of about 150 words each, three
runs back to back: 3.4, 4.0 and 4.3 documents per second, median 144 to 169 ms per
document, p95 313 to 462 ms, 1.0 GB resident. The spread between identical runs is
wider than any difference this file would otherwise report, so the range is the number.
The model is 563 MB of weights plus 34 MB of tokeniser on disk, downloaded once by
`botest model fetch`. Reproduce with `uv run eval/throughput.py --model-dir <dir>`,
on an idle machine.

The rule layer alone runs in about 0.15 ms per document, which is why `gate` over a
large corpus is cheap when it does not need the model.

## Three deliveries, one binary

The command line, the page it serves, and the desktop application are the same core and
the same page.

- **Local.** `botest serve` listens on 127.0.0.1 and serves the page at `/`.
- **Hosted.** `botest serve --public` is the deployable: it binds 0.0.0.0, keeps the
  per-IP rate limit (refusing to start with `--rate-limit 0`), caps one request at 64 KB
  of text, and answers `GET /health`. `Dockerfile` builds that image; the model is not
  baked in but fetched into a volume on first start. Behind a proxy add
  `--trust-forwarded-for` so the limit counts clients rather than the proxy.
- **Desktop.** `app/` is a native window built with [nsh](https://nsh.dev): real
  platform widgets, not a web view, calling the same core in-process. No server, no
  port, and no network at all once the model is installed.
  `cd app && nsh package --target macos|windows|linux`. Real widgets mean the platform's
  own toolkit: on Linux that is GTK 4.14 or newer, so the bundle needs a distribution at
  least as new as Ubuntu 24.04 (glibc 2.39) and `libgtk-4-1` installed. Building it there
  also needs `libgtk-4-dev`. macOS and Windows carry their toolkits themselves.

Texts are scored and dropped in every one of them. The page keeps the last thirty texts
you checked in the browser's own store, or the application's data directory, and nothing
else is written anywhere.

`.github/workflows/release.yml` builds all three for a tag: the command line binaries for
five targets, the desktop bundles for three, and the image from `Dockerfile` - which it
starts and checks answers `/health` and refuses an oversized body, rather than pushing it
to a registry. Nothing is published anywhere by that workflow; the artefacts land on a
draft release. The desktop bundles carry an ad hoc signature, which is to say none that
means anything: macOS and Windows will both say so until they are signed with a
developer identity.

## Limits

- Ten languages are calibrated in this build. Japanese, Russian and Chinese are measured,
  fail, and ship as not supported: they get no verdict and one line naming the language,
  never a level. A missing level is never a clean one.
- **The generated side is a model imitating a document, never a model being an
  assistant.** Every generated example in training and in the held-out set comes from one
  of two instructions: "write a text on the same subject as the passage below, in the same
  genre", or "rewrite this passage". So the positives are model output shaped to look like
  an arXiv abstract, a Stack Exchange answer, a Wikipedia lead or a news report. Not one
  of them is a chat assistant answering a user's question in its own voice - the single
  most common thing anyone will paste into this tool. Of the 1,759 generated documents the
  headline numbers are measured on, 0.0% contain a bulleted or labelled list and 0.1%
  contain an emoji. An assistant-style explainer with labelled paragraphs scores `clean`
  here, on the shipped model and on the multilingual one alike. The numbers above are real
  for the register they were measured on and say nothing about this one.
  It is not a formatting problem: taking 273 generated documents the detector catches and
  re-laying them out as labelled lists, same sentences and same words, moved the median
  score by 0.000 and the catch rate from 96.0% to 94.1%. It is the writing itself.
- The human side of the false-positive numbers is arXiv abstracts, Stack Exchange posts
  and essay-mill prose. Casual registers - chat, messages, lowercase run-on writing -
  are not in it, so the false-positive rate says nothing about them.
- A false-positive rate measured on text that predates generated writing is the
  friendliest case. A 2026 forum post may contain generated passages, and no evaluation
  here can tell a true positive from a false one there.
- The held-out generators are open-weights families. Closed models appear in training,
  so they are not part of that number.
- Short texts are refused rather than guessed at.
- Scores are not evidence. There is no threshold in this repository that should decide
  anything about a person.

## Signals

The rule layer is deterministic and needs no model. Word lists, patterns and thresholds
live in TOML under `crates/botest-features/rules/<lang>/`, so adding a language means
adding data files.

| signal | fires on |
|---|---|
| `excess_vocab` | words and phrases that grew far more common once language models spread |
| `triplet` | three short parallel items in a row, and runs of three sentence fragments |
| `contrastive_frame` | "not X but Y" and "it's not about X, it's about Y" |
| `emdash_density` | dashes above a per-100-word rate |
| `sentence_length_uniformity` | a paragraph whose sentences barely vary in length |
| `hedging_density` | a paragraph thick with hedges |
| `rhetorical_question_header` | a heading or short opening question the text then answers |
| `paragraph_length_uniformity` | paragraphs of nearly equal length |
| `sycophantic_opener` | praise or agreement before any content |
| `chatbot_closer` | sign-offs addressed to the reader |
| `filler_adverb` | adverbs that add emphasis and no information |
| `bullet_uniformity` | lists whose items share one shape |

On its own the rule layer is near chance on 2026 text: it explains marks, it does not
make them. The calibration in use decides whether rule hits move scores at all.

## Model

mmBERT-small with a four-level token head (clean, light, moderate, heavy), run by our
own Candle implementation in pure Rust. Linear layers run Q8_0, except the few that
must stay f32 to keep scores stable. Parity tests compare the Rust path against PyTorch
on fixed reference texts; [DEPENDENCIES.md](DEPENDENCIES.md) records every measurement
and every licence. `training/` produces the model and the binary never imports it.

Input is normalised before scoring - NFKC, invisible characters removed, confusable
letters folded, odd spacing collapsed - and every offset is mapped back, so spans still
point into the text you passed in.

## Build and test

```sh
cargo test --workspace                 # parity runs when a model is on disk
cargo clippy --workspace --all-targets
cd training && uv run --with pytest pytest -q
```

## License

Apache-2.0.

A measurement of the text, not evidence about a person.
