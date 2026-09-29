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

`model fetch` downloads the model into `~/.cache/botest` and checks every file against
a pinned SHA-256. Without a model, `--no-model` runs the rule layer alone, which is not
enough to judge anything: it marks patterns, it does not produce a verdict.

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
  "model": { "name": "botest-v1-r7", "revision": "abc32620dd4f", "quant": "f32" },
  "lang": "en",
  "doc": { "score": 0.62, "level": "moderate", "confidence": 0.81,
           "low_confidence": false, "words": 212, "assessable": true },
  "spans": [
    { "start": 120, "end": 188, "text": "...", "score": 0.83, "level": "heavy",
      "signals": ["triplet", "excess_vocab:delve"], "model": 0.88, "features": 0.4,
      "hits": [{ "start": 131, "end": 137, "text": "delves", "signal": "excess_vocab:delve", "reason": "..." }] }
  ],
  "summary": { "top_signals": ["triplet", "excess_vocab"], "worst_spans": [0, 4] },
  "calibration": { "version": "v1-r7", "calibrated": true }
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
eval/round.sh r7          # held-out and attacked held-out, tables plus the operating point
eval/run.sh               # the repository fixtures, a smoke test and nothing more
```

The held-out set holds twelve generator families that produced no training data,
prompts whose wording never appears in training, and human text from three domains,
each verified pre-2022 per row except the essay-mill prose, whose dates cannot be
verified ([training/DATING.md](training/DATING.md)).

| measure, round 7, English | clean | with surface attacks |
|---|---|---|
| document AUROC, held-out | 0.988 | 0.988 |
| true positives at 5% false positives | 0.971 | 0.970 |
| human text flagged, forum posts | 0% | 0% |
| human text flagged, technical prose | 2% | 2% |
| human text flagged, essay-mill prose (dates unverified) | 7% | 7% |
| generated text caught, by domain | 87-97% | 89-97% |
| sentence ECE | 0.014 | 0.014 |
| spliced documents: the inserted run stands out, both directions | 100% | - |

The second column is the same documents after typos, whitespace changes, synonym swaps,
homoglyph substitution and invisible characters. The attacks used to cost 5.2 points of
recall; after training on perturbed text they cost 0.1.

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
- **Desktop.** `desktop/` is a Tauri application that loads the same page from its
  bundle and calls the same core in-process: no server, no port, and no network at all
  once the model is installed. `cd desktop/src-tauri && cargo tauri build`.

Texts are scored and dropped in every one of them. The page keeps the last thirty texts
you checked in the browser's own store, or the application's data directory, and nothing
else is written anywhere.

## Limits

- One language is calibrated in this build. Every other language gets no verdict.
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
