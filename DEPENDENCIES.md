# Dependencies

Models and data this repository downloads or bundles, with licences and pinned versions. Rust crates are listed in `Cargo.lock`.

## Placeholder scorer (stage 1)

| field | value |
|---|---|
| Hugging Face path | `onnx-community/tmr-ai-text-detector-ONNX` |
| file | `onnx/model_int8.onnx` plus tokenizer and config |
| revision | `b9aa251e5bcda7e429fcc936767d921435945b60` |
| base model | `Oxidane/tmr-ai-text-detector` |
| architecture | RoBERTa-base sequence classifier, 2 labels, 512 tokens |
| licence | MIT |
| language | English |
| manifest | `crates/botest/models/placeholder.toml` (SHA-256 per file) |

This is a stand-in. It classifies whole sequences, so the scorer runs it on sentence windows and gives every token in a sentence the same score. Slice 3 replaces it with a trained mmBERT token-level model under Candle.

Two properties of the int8 build, measured with `parity/quant_drift.py` on the eight texts in `parity/reference_texts.jsonl`:

- Its dynamic activation quantisation computes scales over the whole input batch, so padding and neighbouring rows change each row's logits. The scorer runs one sequence at a time.
- Logits depend on the ONNX Runtime graph optimisation level. The manifest pins `basic`, the level at which the Rust path and Python onnxruntime agree to within 1e-7. At that level the int8 log-odds differ from the fp32 export of the same model by 0.185 on average over those texts.

## Token-level scorer (slice 3)

| field | value |
|---|---|
| base encoder | `jhu-clsp/mmBERT-small` (MIT), revision `abc32620dd4f6ab06f5fbe905dc25f310618e09f` |
| architecture | ModernBERT: 22 layers, hidden 384, 6 heads, sliding-window attention of 128 on two of every three layers, rotary positions |
| head | ModernBERT token classification head, four outputs (clean, light, moderate, heavy) |
| runtime | Candle 0.11, pure Rust; linear layers Q8_0 through `QMatMul`, everything else f32 |
| format | `training/src/botest_training/export.py` writes the directory the scorer loads |

`jhu-clsp/mmBERT-base` is the spec's first choice. The pipeline starts with small and moves to base only if small measurably fails the gates.

Parity, measured by `crates/botest-core/tests/parity.rs` on `parity/reference_texts.jsonl` plus one 462-token text that crosses the sliding window:

- Rust f32 against PyTorch f32: max abs logit difference 2.2e-4.
- Rust with Q8_0-rounded weights against PyTorch with the same rounding: 1.0e-4.
- Rust Q8_0 against Rust f32 on the untrained head: logits move by up to 4.4. The same rounding simulated in PyTorch moves them just as far, so the size comes from the model's sensitivity, not the code. Most of it enters through the head's dense layer and LayerNorm. The Q8_0 bound in `parity/tolerance.toml` is enforced once a trained head exists.
- On the smoke-trained head (300 steps, `training/run.sh smoke`), Q8_0 everywhere moved the genericness probability by up to 0.236, against the 0.05 bound. Keeping `head.dense` and every `mlp.Wo` in f32 (about a quarter of the linear weights) held it to 0.018. The export writes that choice into `model.toml` as `f32_layers`, and it is measured again on every trained model.
- Measured on the trained models, same test, same nine reference texts: round 5 with `head.dense` and `mlp.Wo` in f32 moved the probability by 0.032, inside the bound. Round 6 with the same list moved it by 0.093, outside it. Probing each layer on its own showed no single culprit, so the whole feed-forward stays f32 for round 6 (`head.dense`, `mlp.Wo`, `mlp.Wi`), which holds the drift to 0.045.
- No speed claim is made here yet. Timing 200 documents per configuration on this laptop gave 2.99, 2.04 and 1.57 documents per second for the *same* configuration in three runs, because the machine was doing other work each time; the spread between configurations is smaller than the spread between repeats. What is measured is memory, which barely moves - 1.05 to 1.14 GB from fully quantised to fully f32 - because the embedding table nobody quantises is 70% of the parameters. A throughput table belongs in the README, measured on an idle machine with repeats and on x86 in CI, and `eval/throughput.py` is the script that will produce it.
- Round 7 cannot be quantised at Q8_0 at all within the bound, and ships in f32. Measured with `parity/choose_f32_layers.sh`: `head.dense` alone 0.229, plus `mlp.Wo` 0.088, plus `mlp.Wi` 0.071, all against the 0.05 bound. The only exception list that cleared it, 0.033, left `attn.Wo` as the single quantised matrix - 2.3% of the parameters, which is not worth a precision mode. Sensitivity to rounding is a property of the trained weights, not of the architecture: round 5 sat at 0.032 with two exceptions, round 6 at 0.045 with three, round 7 needs all of them. `model.toml` therefore says `quant = "f32"` for this model and the report says `f32`.
- The rounding costs nothing that can be measured on the task. Round 6 scored the whole frozen held-out set twice, once through the shipped Q8_0 path and once with every linear layer in f32: true-positive rate at 5% false positives 0.962 against 0.961 clean, 0.966 against 0.965 attacked, document AUROC 0.988 either way. So the 1.3 points of clean recall round 6 lost against round 5 are the training, not the arithmetic.
- The Q8_0-weights reference script now reads `f32_layers` from `model.toml` and leaves those matrices alone, as the Rust scorer does. Before that fix it quantised them and disagreed with the Rust path by 0.32 on a trained model, a harness bug rather than a model one; with it the two agree to 2.7e-5.

## Runtime

- `ort` 2.0.0-rc.13 with ONNX Runtime binaries downloaded at build time.
- `tokenizers` 0.23 (pure Rust regex backend).
- `candle-core` and `candle-nn` 0.11.
- `whatlang` 0.18 (MIT), pure Rust, no default features: which language a text is in,
  when the caller does not say. It replaced counting stop words from the rule files,
  which could only ever recognise a language somebody had written a full rule set for -
  English and German - so Spanish text came back unidentified while Spanish was passing
  its gates. An unreliable verdict (`is_reliable()` false) is turned into no verdict, and
  `crates/botest-features/src/lib.rs` maps its ISO 639-3 codes to the 639-1 codes the
  calibrations use, leaving anything unmapped as its own code rather than as a guess.
  Measured on 300 held-out human documents per language: German, English, Spanish,
  French and Portuguese 100% correct, Russian 99%, Japanese 90% with 3% unidentified.

## Fixture sources

All public domain. `fixtures/build_human.py` rebuilds the human side and `fixtures/README.md` lists every source.

- Project Gutenberg texts by authors whose works are in the public domain.
- Federal Register rule abstracts from March 2016, works of the US federal government.
- Articles of the Grundgesetz, amtliche Werke under § 5 UrhG.

## Training losses and heads

- The RLCD loop in `training/src/botest_training/train.py` is adapted from Laya
  (`NandhaKishorM/laya`, Apache-2.0): Gaussian perturbation of the logits, a strictly
  proper scoring rule over the perturbed distributions, and an advantage-weighted
  policy gradient. Laya scores one decision per question; here every token is one
  question over the four levels.
- The auxiliary heads (generator family, domain, attack type) are weighted against the
  level loss by learned uncertainty rather than hand-set weights: Kendall, Gal, Cipolla.
  Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and
  Semantics. CVPR 2018.
- The surface attacks used for the frozen attacked set and for training-time
  augmentation (character typos, whitespace, synonym swap, homoglyphs, invisible
  format characters) are the cheap evasions reported in the multi-task detection
  literature; the list and the rates are ours, in `training/src/botest_training/attacks.py`.

## Research the word lists draw on

- Kobak, González-Márquez, Horvát, Lause. Delving into LLM-assisted writing in biomedical publications through excess vocabulary. Science Advances, 2025.
- Juzek, Ward. Why Does ChatGPT "Delve" So Much? Exploring the Sources of Lexical Overrepresentation in Large Language Models. COLING 2025.
