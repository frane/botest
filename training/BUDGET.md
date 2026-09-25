# Budget, slice 2

Ceiling: 200 EUR in total. Nothing in this directory spends money unless someone runs `./run.sh v1` with an OpenRouter key on a rented GPU. `DRY=1 ./run.sh v1` prints every generation estimate and spends nothing.

## Status

The English-only correction of 2026-09-23 was withdrawn on 2026-09-25: v1 is multilingual, and a language ships as supported only if it passes its own gates on its own frozen held-out set. Languages that fail ship as "not supported" with a clear message, never as a level. Training is approved (2026-09-22). The stage 1 gate was withdrawn; the blind comparison moves to the end as the acceptance test. Frane authorised Hugging Face compute: HF Jobs is the GPU box and the HF inference router supplies the 2026 open-weights generators. The closed-model sample waits for an OpenRouter key.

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
| round 6, robustness | one A100 round, no new data | about 3 USD | |
| total so far | | about 73 USD of the 200 EUR ceiling | |

The German generation above was bought before the English-only correction and is now
part of the multilingual plan rather than a leftover.

## Languages round

Budget expectation from the channel: about 5 USD of generation per language plus one
joint training run of 10-15 USD, inside the remaining ceiling of about 110 EUR. Tier
order, spend stops when the budget is used: tier 1 en, es, pt, fr, de, zh, ja, ru;
tier 2 it, ko, id, tr, pl, nl; tier 3 ar, hi. A language whose DRY estimate comes in
well above 5 USD is skipped with the reason written down rather than allowed to eat
another language's budget. The per-language estimate is posted before anything is
generated.

Every API call counts reported token usage against `--max-usd` and stops at the cap. A model missing from `configs/prices.yaml` is refused. HF Jobs run with a `--timeout`.

## Where the money must not go

- No generator training against this score.
- No second full data pass because a gate failed. Fix the data plan instead, and write down why.
