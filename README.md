# bloat-clearing

A local prose critic. It reads a draft, marks the sentences that read generic or formulaic, names the pattern behind each mark and returns byte offsets, so whoever is writing can fix those sentences and leave the rest alone. That writer might be a person, a coding agent or a CI job.

It gives feedback inside the writing loop. It is not a verdict on who wrote a text. The output never labels text as machine-made and never prints a percentage that could be read as the odds of it. You get one of four levels (clean, light, moderate, heavy) and the named signals.

A false positive here costs one unneeded rewrite. That is the whole reason this framing works where policing does not.

## Install

```sh
cargo install --path crates/bloat-clearing
bloat-clearing model fetch
```

`model fetch` downloads the stage 1 placeholder model (about 130 MB) into `~/.cache/bloat-clearing` and checks each file against a pinned SHA-256. Without it, pass `--no-model` and the rule layer runs alone.

## Use

```sh
echo "Great question! Let's delve into it." | bloat-clearing score --lang en
bloat-clearing report draft.md            # readable, with the worst spans first
bloat-clearing gate --max 0.4 README.md   # exit 1 above the line
bloat-clearing rerank a.md b.md c.md      # least generic first
bloat-clearing diff draft.md polished.md  # edit ratio and both scores
bloat-clearing serve                      # same JSON over HTTP on 127.0.0.1:8177
bloat-clearing mcp                        # MCP server on stdio
```

`report` also answers to `candidly`. Every command takes `--lang`, `--format markdown|plain` and `--json` where the default output is text.

Exit codes are stable: 0 for success, 1 when a gate fails, 2 for bad input, 3 when the model cannot load.

## Output

`score`, `POST /score` and the MCP `score` tool return the same JSON:

```json
{
  "model": { "name": "placeholder-roberta-int8", "revision": "b9aa251e...", "quant": "int8" },
  "lang": "en",
  "doc": { "score": 0.62, "level": "moderate", "confidence": 0.81, "low_confidence": false, "words": 212 },
  "spans": [
    { "start": 120, "end": 188, "text": "...", "score": 0.83, "level": "heavy",
      "signals": ["triplet", "excess_vocab:underscore"],
      "hits": [{ "start": 131, "end": 142, "text": "underscores", "signal": "excess_vocab:underscore", "reason": "..." }] }
  ],
  "summary": { "top_signals": ["triplet", "hedging_density"], "worst_spans": [0, 4, 7] }
}
```

Offsets count bytes into the original input. The report also carries per-paragraph scores, the calibration version, a digest of the rules in use and plain notes on what ran. [docs/scoring.md](docs/scoring.md) defines every number.

## Signals

The rule layer is deterministic and needs no model. Word lists, patterns and thresholds live in TOML under `crates/bloat-clearing-features/rules/<lang>/`, so adding a language means adding data files.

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

English and German have rule sets. Other languages get the structural signals only, and the report says so.

## Model

Two scorers sit behind one `Scorer` trait, and `model.toml` in the model directory picks between them.

- The stage 1 placeholder is an existing RoBERTa-base sequence classifier in int8 ONNX. It is English only and runs over sentence windows. This is what `model fetch` installs.
- The token-level model is mmBERT with a four-level head, run by our own Candle implementation in pure Rust. Linear layers run Q8_0, except the few that must stay f32 to keep scores stable. `training/` produces it. No trained model is published yet.

[DEPENDENCIES.md](DEPENDENCIES.md) names both and records the parity measurements. Parity tests compare the Rust paths with PyTorch and with Python onnxruntime on fixed reference texts.

The placeholder's calibration is hand-set and every report says `calibrated: false`. [eval/RESULTS.md](eval/RESULTS.md) holds the smoke numbers from the repository fixtures, produced by `eval/run.sh`. They show the pipeline working and nothing more.

## Surfaces

- **MCP server.** `bloat-clearing mcp` exposes `score`, `gate` and `rerank`. Point a coding agent at it and have it rewrite the spans it gets back.
- **CI gate.** `bloat-clearing gate --max 0.4 docs/*.md` fails the job above the line. This README runs through it in CI, and when it fails we fix the prose and keep the threshold.
- **HTTP.** `bloat-clearing serve` answers `POST /score`, `/gate`, `/rerank` and `/diff`, with `GET /health` for the model and calibration versions. It keeps no text, logs no request bodies and limits requests per IP. `GET /` serves a small demo page.

## Training

`training/` holds the Python pipeline that builds data, trains, calibrates and exports the token model. The shipped binary never imports it. `training/run.sh smoke` runs every stage on a laptop, and [training/BUDGET.md](training/BUDGET.md) holds the plan for the real run.

## Build and test

```sh
cargo test --workspace            # parity runs when the model is on disk
bloat-clearing model fetch && cargo test -p bloat-clearing-core --test parity
eval/run.sh                       # rebuilds eval/RESULTS.md
```

## License

Apache-2.0.

Writing feedback, not evidence.
