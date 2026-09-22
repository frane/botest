# Training pipeline

Python, separate from the shipped tool. It produces a model directory (`model.safetensors`, `config.json`, `tokenizer.json`, `head.json`, `model.toml`) and a calibration JSON. The Rust binary loads both, and nothing in the product imports Python.

```sh
uv sync
./run.sh smoke        # the whole pipeline on a laptop in minutes; spends nothing
DRY=1 ./run.sh v1     # the real plan, printing generation estimates only
```

## Stages

1. `build` collects the sources named in a config into leak-free train, val and test splits (by source group) and writes `DATA.md` with counts, licences and how each human side is dated.
2. `gen` fills the gaps the public sets leave: 2026 models, German, and polished human text with a recorded edit ratio. It runs open models through vLLM on the GPU and a capped frontier sample through OpenRouter.
3. `train` fine-tunes mmBERT with a four-level token head. The default loss adapts Laya's RLCD loop (NandhaKishorM/laya, Apache-2.0) to tokens. `--loss ordinal` is the fallback the spec names.
4. `calibrate` fits temperature and level thresholds per language on validation data and writes the calibration JSON.
5. `export` writes the model directory for the Candle scorer.
6. The Rust `bloat-clearing-eval --gates` measures the shipped path (Candle, Q8_0) on the test split: ECE per language, sentence AUROC, and false positives per domain.
7. `mine` scores large human corpora and keeps what the model wrongly flags. `gen --mode mirror` writes generated counterparts of those documents, and the next round trains on both. The plan runs two rounds.

Legal and expository human text (Federal Register, EUR-Lex, Wikipedia) are hard negatives from the first round, not something mining finds later.

## Labels

Every token gets a distribution over clean, light, moderate and heavy. Human text is clean and generated text is heavy. In a polished text, the words the revision kept are clean, and the words it changed get a level from the document's word edit ratio. `labels.py` holds the rules.

## Numbers

Metrics land as Markdown in `runs/<plan>/<round>/METRICS.md`. The smoke run checks the plumbing, and its numbers mean nothing about the real model. No accuracy claim goes into the repository unless a script here reproduces it.
