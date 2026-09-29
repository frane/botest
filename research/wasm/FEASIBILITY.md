# Running this detector in a browser

Feasibility only, as asked: no build commitment, and no student model trained without a
decision to train one. Everything below with a number attached was measured on
2026-09-29 against round 7, the shipped model; everything without one is marked as not
measured, because the difference matters more than the completeness.

## What was measured

**The code compiles to WebAssembly.** `botest-core` with the Candle scorer builds for
`wasm32-unknown-unknown`, needing one flag for `getrandom`
(`RUSTFLAGS='--cfg getrandom_backend="wasm_js"'` and its `wasm_js` feature). The
compiled module is **36 KB** in release. So the port is not blocked by the code: the
tokeniser, the rule layer, the fusion and the ModernBERT forward pass all cross.

**The model does not fit a browser tab.** The download is the whole problem:

| part | f32, as shipped | 8-bit embeddings |
|---|---|---|
| embedding table (256,000 x 384) | 393 MB | 104 MB |
| everything else (22 layers, head) | 170 MB | 170 MB |
| **total** | **563 MB** | **274 MB** |

Plus 34 MB of tokeniser. Peak resident memory scoring documents natively is 1.02 GB,
and nothing about WebAssembly makes that smaller: wasm32 addresses 4 GB in total and a
tab that takes a gigabyte to answer one question is not a web page.

**Lower precision on the embedding table**, measured with
`parity/embedding_precision.py` on the nine parity texts, against the same 0.05 bound
the Q8 test uses:

| embedding precision | worst probability drift | table |
|---|---|---|
| f32 | - | 393 MB |
| 8-bit | 0.034 pass | 104 MB |
| 6-bit | 0.068 FAIL | 80 MB |
| 4-bit | 0.299 FAIL | 55 MB |

So **fp4 is not available to this model**, and not marginally: 4-bit embeddings move the
score six times the bound. The linear layers are worse - round 7 fails at *eight* bits
with the whole feed-forward exempted (0.071), which is why it ships in f32
(DEPENDENCIES.md). The embedding table is the forgiving tensor because it is a lookup:
one row per token, never multiplied, so its error does not compound through the network.

8-bit embeddings do pass and would halve the download for every delivery, not only the
browser. Two reasons not to treat that as settled: 0.034 spends two thirds of the error
budget, and the multilingual round trains the same 256,000 rows to carry seven languages
rather than one, which is a different sensitivity that has to be measured again.

## What was not measured

**Time per document in Chrome and Safari, with and without WebGPU.** Getting a real
number means a wasm-bindgen harness, the model in the browser's cache storage, and a
page to run it - a day's work that is only worth spending if the download question has
an answer, and it does not. Native time is 144-169 ms median per document on an
M-series laptop; the honest thing to say about the browser is that it would be slower
by some factor nobody here has measured, not a number copied from someone else's
benchmark. Candle's WebGPU backend exists but is young, and a WebGPU path would need its
own parity measurement before any score from it could be published.

## What would make it possible

Not quantisation. A smaller model, and specifically a smaller **vocabulary**, because
that is where 70% of the bytes are:

| | round 7 | a student sized for a browser |
|---|---|---|
| vocabulary | 256,000 | ~32,000 |
| embedding table | 393 MB f32 | ~13 MB at 8-bit |
| layers | 22 | 6-8 |
| rest of the model | 170 MB | ~20-30 MB |
| **download** | **563 MB** | **~40 MB** |

A 40 MB download is a web page; 274 MB is not. That shape needs distillation from the
shipped model with a retrained tokeniser, and quantisation-aware training if the student
is to survive the 8-bit rounding this model cannot.

**The question that decides it is not size but whether such a student still passes the
gates**: document AUROC >= 0.93, false positives <= 5% per domain, sentence ECE < 0.1,
splice localisation >= 80% in both directions, and the attacked-set numbers round 7 now
holds. A student that misses them is not a smaller detector, it is a worse one, and
publishing it as the browser version would put the weakest model in front of the most
casual users - the people least able to judge what a score is worth.

## Recommendation

1. Take the 8-bit embedding table for the deliveries that already exist, after
   re-measuring it on the multilingual model. It halves every download and costs 0.034
   of a 0.05 budget.
2. Do not port this model to the browser. 274 MB and a gigabyte of memory is not a web
   page, whatever the frame rate turns out to be.
3. Decide the student separately, on the gates rather than on the size. If it is wanted,
   the first measurement is cheap: distil at 32k vocabulary and 8 layers, run the same
   gates, and publish the table whether it passes or fails.
