# Budget, slice 2

Ceiling: 200 EUR in total. Nothing in this directory spends money unless someone runs `./run.sh v1` with an OpenRouter key on a rented GPU. `DRY=1 ./run.sh v1` prints every generation estimate and spends nothing.

## Status

Not spent. The stage 1 decision gate failed on 2026-09-22 (rerank winner preferred 5 of 13 blind pairs, first sample 8 of 13; see eval/preference/README.md). The spec says to stop before spending on a model in that case. Everything below is the plan for when Frane decides otherwise.

## Estimate

Estimates, not quotes. GPU prices move, so check them at rental time. OpenRouter prices come from `configs/prices.yaml`, read on 2026-09-22.

| item | basis | estimate |
|---|---|---|
| open-model gap generation (vLLM) | 46k jobs across 5 open models, about 2 H100 hours as the spec plans; spot H100 assumed at 2 to 3 USD per hour | 4 to 6 USD |
| training, mmBERT-small, 3 rounds x 2 epochs | about 0.4B tokens per round; about 1 H100 hour per round at 40% utilisation | 6 to 9 USD |
| training, mmBERT-base, only if small measurably fails | about 2.5x small | 15 to 23 USD |
| frontier sample (OpenRouter) | 5,000 documents in the first round (mirror and polish, en and de), hard caps of 12 and 8 USD per language | at most 40 USD |
| hard-negative mirrors (OpenRouter) | 2 rounds x 2 languages, hard cap 6 USD each | at most 24 USD |
| idle and setup time on the GPU | doubling the GPU lines | 10 to 15 USD |
| S3-compatible storage | a few GB for a month | under 1 USD |
| total, small only | | about 85 to 95 USD |
| total, with base | | about 100 to 118 USD |

Every OpenRouter call counts reported token usage against `--max-usd` and stops at the cap. A model missing from `configs/prices.yaml` is refused.

## Where the money must not go

- No generator training against this score.
- No second full data pass because a gate failed. Fix the data plan instead, and write down why.
