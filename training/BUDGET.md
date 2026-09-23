# Budget, slice 2

Ceiling: 200 EUR in total. Nothing in this directory spends money unless someone runs `./run.sh v1` with an OpenRouter key on a rented GPU. `DRY=1 ./run.sh v1` prints every generation estimate and spends nothing.

## Status

v1 is English only for the calibrated model path (spec correction 2026-09-23); a further language is a data contribution that repeats these stages with `--lang` set. Training is approved (2026-09-22). The stage 1 gate was withdrawn; the blind comparison moves to the end as the acceptance test. Frane authorised Hugging Face compute: HF Jobs is the GPU box and the HF inference router supplies the 2026 open-weights generators. The closed-model sample waits for an OpenRouter key.

## Estimate

Estimates, not quotes. Prices come from `configs/prices.yaml` (read 2026-09-22) and the HF Jobs hardware list.

| item | basis | spent or estimated | cap |
|---|---|---|---|
| probes | one request per model | 0.07 USD, spent | |
| 2026 open-weights generation, HF router (en and de) | 31,235 texts from 14 models | 38.31 USD, spent | 38 USD |
| literary generation, HF router (en and de) | 12,883 texts | 17.9 USD, spent | 18 USD |
| hard-negative mirrors, rounds 1 and 2 | 862 texts | 1.1 USD, spent | 6 USD |
| closed frontier sample | local agent CLIs in print mode, about 4,700 texts | 0 USD: covered by the local subscriptions | |
| training and mining on HF Jobs | four A100 rounds and two A10G mining runs | about 12 USD, spent | job timeouts |
| remaining English-only rounds | one A100 round each | about 4 USD each | |
| total so far | | about 70 USD of the 200 EUR ceiling | |

The German generation above was bought before the English-only correction; it stays in the repository as the starting point for a German contribution. No further German spending is planned for v1.

Every API call counts reported token usage against `--max-usd` and stops at the cap. A model missing from `configs/prices.yaml` is refused. HF Jobs run with a `--timeout`.

## Where the money must not go

- No generator training against this score.
- No second full data pass because a gate failed. Fix the data plan instead, and write down why.
