# Budget, slice 2

Ceiling: 200 EUR in total. Nothing in this directory spends money unless someone runs `./run.sh v1` with an OpenRouter key on a rented GPU. `DRY=1 ./run.sh v1` prints every generation estimate and spends nothing.

## Status

Training is approved (2026-09-22). The stage 1 gate was withdrawn; the blind comparison moves to the end as the acceptance test. Frane authorised Hugging Face compute: HF Jobs is the GPU box and the HF inference router supplies the 2026 open-weights generators. The closed-model sample waits for an OpenRouter key.

## Estimate

Estimates, not quotes. Prices come from `configs/prices.yaml` (read 2026-09-22) and the HF Jobs hardware list.

| item | basis | estimate | cap |
|---|---|---|---|
| probes | one request per model, three probes | 0.07 USD, spent | |
| 2026 open-weights generation, HF router | 46k jobs (mirror 15k plus polish 8k per language), 8.6M in and 6.8M out tokens, 14 models at a mean 0.76 / 2.87 USD per M | 26 USD, 39 with 50% reasoning margin | 38 USD |
| hard-negative mirrors, HF router | 2 rounds x 2 languages x 3k jobs | about 10 USD | 16 USD |
| closed frontier sample, OpenRouter | 5k documents; waits on the key | 6.7 USD | 40 USD |
| training on HF Jobs, mmBERT-small | a100-large at 2.50 USD/h, 3 rounds of about 1.5 h | about 11 USD | job timeouts |
| mining on HF Jobs | a10g-large at 1.50 USD/h, 2 rounds of about 1 h | about 3 USD | job timeouts |
| mmBERT-base, only if small fails on the 2026 fixtures | about 2.5x small training | about 28 USD | |
| total without base | | about 60 to 75 USD | |
| total with base | | about 90 to 105 USD | |

Every API call counts reported token usage against `--max-usd` and stops at the cap. A model missing from `configs/prices.yaml` is refused. HF Jobs run with a `--timeout`.

## Where the money must not go

- No generator training against this score.
- No second full data pass because a gate failed. Fix the data plan instead, and write down why.
