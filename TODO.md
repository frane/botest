## The sentence scorer does not separate human from machine on mixed text

Measured 2026-11-15, and this supersedes the three causes listed below: they are real but
secondary. On `fixtures/splice_ontopic/en.jsonl` - the same-topic fixture, where the
inserted passage shares the host's subject so the model cannot win on topic drift alone:

| | n | <0.001 | 0.001-0.1 | 0.1-0.9 | >0.9 | median |
|---|---|---|---|---|---|---|
| generated sentences | 945 | 0.0% | 83.3% | 12.1% | 4.7% | 0.00867 |
| human sentences | 2229 | 0.0% | 90.6% | 6.0% | 3.4% | 0.00712 |

The two distributions overlap almost completely. The median generated sentence and the
median human sentence are 0.0016 apart. No threshold placed anywhere between them
separates the populations, which is what localisation AUROC 0.629 means in plain terms.

**Consequence for the product:** three intensity levels on a sentence are not supportable
by this signal, and neither is ranking. `sentence_thresholds` was going to be filled from
human validation sentences at the pre-registered rule in `calibration.rs` (light 10%,
moderate 5%, heavy 1% of human prose). It was fitted and **deliberately not written**: on
25,535 human validation sentences across nine languages the fitted cuts land within
0.00001 of each other in five languages (fr 0.00079 / 0.00080 / 0.00085), because 99.5%
of human sentences score below 0.1 and only 0.2% fall between 0.1 and 0.9. Cutting a
spike at three percentiles produces three numbers, not three levels.

What this does not touch: the document verdict, which is measured and good (AUROC 0.952
nl to 0.987 en). The decision in front of the owner is whether sentence marks ship as a
single tentative state with the limit stated, or do not ship until localisation clears
its 0.85 bar.

Reproduce:

    ./target/release/botest-eval --model-dir <model> --calibration <model>/calibration.json \
        --fixtures <dir holding splice/en.jsonl from fixtures/splice_ontopic> --gates \
        --dump-sentences ontopic_sent.csv
    ./target/release/botest-eval --model-dir <model> --calibration <model>/calibration.json \
        --data training/runs/v1/chat/val_human_sample.jsonl --dump-data-sentences val_sent.csv

## Sentence marks are the weak half, and the gate does not say so

Found by pasting a real email into the window, 2026-11-12. CORRECTED after measuring:
the sentence scorer is **not** degenerate - on co-written text it gives 51 distinct
scores across 209 sentences, spread over all four levels. The email came out uniformly
`strongly` because it is uniformly machine-written. What is real is below.

A forwarded German thread, 803 words: 62 sentences marked, Among them a fax number, a phone number, an email address, a URL, the
commercial-register line and the board-of-management name list - 26 of the 62 marks are
contact, legal or quoted-header boilerplate, which is not prose and which the model has
no opinion about.

Three separate causes, none of them the weights:

1. **Sentences are judged by the document's thresholds.** `sentence_thresholds` is
   `null` for all nine languages, so `level()` falls back to `thresholds`. German's
   document `heavy` is 0.0347, fitted against a *document* false-positive budget. Any
   sentence over 3.5% therefore reads `strongly`. A per-sentence operating point has
   never been fitted; the field exists and has never been filled.

2. **The sentence scores saturate.** At the precision the product reports (`round()` to
   three decimals) every marked sentence in a flagged document is `0.999` and every
   sentence in a clean one is `0.000`. Measured across four real texts: 62/62 at 0.999,
   25/25 at 0.999, 5/5 at 0.000. Whatever the underlying values do in the fourth
   decimal, what ships is two numbers, so the per-sentence confidence the window prints
   carries no information.

3. **The sentence gates cannot see either problem.** `eval/runs/*/<lang>.md` says it in
   its own words: "Every sentence inherits its document's label." A sentence head that
   does nothing but reproduce the document verdict scores well on that proxy, which is
   why sentence ECE and the sentence AUROC proxy both pass while the feature is unusable.

What this costs: the marked view is the product. A document level could be right and the
thing a reader actually looks at - which sentence, how strongly - is noise. Ranking is
affected too: `worst_spans` and the `Marked passages` list sort by score, and with one
distinct value that order is arbitrary.

What it needs, in order: a sentence-level operating point fitted on sentence labels
rather than inherited ones; a sentence gate measured on real sentence labels, which
means a frozen set that has them; and a rule that keeps non-prose segments - quoted
headers, signatures, contact blocks, legal footers - out of the marked set rather than
scoring them at all. None of it is a weights problem and none of it is reachable from
the gates as they stand.

# Open work

What is not done, why it is not done, and what unblocks it. Everything here is money or
time, not a property of the problem: the four limits that are permanent — short text,
human writing that genuinely reads as generated, no ground truth for a co-written
sentence, and a detector always being a snapshot of the models that existed when it was
trained — are the category's, not this project's, and are documented in LIMITATIONS.md
rather than here.

## Model families

Measured by `eval/gates_families.sh` on the published fp16 weights, at each language's
own 5% false-positive threshold, over the frozen per-family held-out sets. Every number
here is reproducible from the repository; the ones this table carried before were not,
and they were wrong - Grok's English was recorded as 52% and measures 71%.

| family | docs measured | round 12 catches | weighted | blocked by |
|---|---|---|---|---|
| GPT | 515 | 92-99% | 0.961 | — |
| Mistral | 40 | 93-100% | 0.950 | API key for the rest |
| Gemini | 19 | 95% (en only) | 0.947 | quota to ~14 Nov |
| Claude | 108 | 93-94% | 0.935 | strict pairing, below |
| Grok | 297 | **63-90%** | 0.795 | xAI balance |
| open-weights (16 models) | ~3,000 | 82-92% | — | — |

The open-weight row is the one number still taken from inside the per-language sets rather
than broken out per family, so it keeps its old range. The Claude row covers the 108
strictly-paired documents in the frozen per-family directory (18 German, 90 English); the
other ~1,000 Claude documents are an earlier draw of the same corpora and are not in it.

### Grok — the one number that matters

Round 12 catches **71% of Grok's English** and 63% of its Italian against 92-99% for GPT,
and Grok is last by a wide margin in every language it is measured in. The cause is not
subtle: **no Grok document has ever been in training.** All 297 we hold are held-out sets
built to measure with, and a family the training data does not contain is a family the
detector does not know.

The older figures in this file (52% English, 60% Italian) were produced by hand outside
the repository and are superseded. The gap is still the largest of any family and the
conclusion does not change, which is the useful thing about replacing a number you cannot
reproduce with one you can: usually it moves and the decision stands.

The fix is written and ready: `training/build_grok_train.sh` generates 180-300 documents
per language, worst languages first, from sources that exclude every frozen id and draw
from train and val so a tenth reaches validation where `calibrate.py` can fit against it.

It failed on 7 November with `402 Payment Required: Grok Build usage balance exhausted`,
300 of 300. **Unblocks with xAI credit**, then one run and one training round.

### Mistral

27 German documents. Through the Vibe agent CLI it measured **$0.056 and four minutes a
usable document** — 176 calls for 25 documents, because the harness re-sends ~15,000
tokens of system prompt per paragraph. Through Mistral's plain API the same 870 documents
are well under a dollar and an hour: `gen.py` already speaks the OpenAI protocol for
`openrouter`, and `api.mistral.ai` is the same protocol. **Unblocks with
`MISTRAL_API_KEY`** as an environment variable rather than the Keychain login Vibe uses.

### Gemini

19 documents. Antigravity reports `Individual quota reached`, and the window moved *out*
when a retry spent a few calls — 157 hours on 4 November, 167 hours on 7 November.
**Unblocks ~14 November, or with the paid API.**

### Claude, strict pairing

English is complete (90 documents from the same sources as GPT and Grok). The other eight
languages have Claude sets from an earlier, different draw of the same corpora (1,015
documents), so they are comparable but not strictly paired.

`training/claude_heldout_daily.sh` does one language per run and resumes where a
rate-limit left off. It is deliberately **not scheduled**: it spends Frane's personal
subscription, and the gain is methodological tidiness rather than a missing measurement.

## Release

Done:

- [x] Weights published to `fbandov/botest` on Hugging Face, **public**. Verified from
      an empty cache with no credentials at all: 5 files fetched, every hash checked,
      and the fetched copy scores a German text. A stranger with the binary needs
      nothing else.
- [x] `crates/botest/models/default.toml` pins that repository at commit
      `16e00b5b`, with a sha256 per file. Generated by `training/make_manifest.py`.
- [x] `botest model fetch` verified end to end from an empty cache against the real
      endpoint: 316 MB in 12 seconds, every hash checked, and the fetched copy scores.
- [x] fp16 ships. Parity against f32 on 400 German held-out documents: max difference
      0.0025, 338/400 identical, zero verdict changes.
- [x] `desktop/src-tauri` removed; `.github/workflows/release.yml` builds `app/` with
      `nsh package` for macOS, Windows and Linux instead.
- [x] `botest model install <dir>` verifies and copies into the cache rather than
      linking at a build directory.
- [x] macOS bundle built and launched: 23 MB, ad hoc signed, icon, 1200x800 window.

Open:

- [ ] **Spanish fails its own false-positive gate on the published weights, and the
      published calibration judges it anyway.** This is the blocker: it stops `EVAL.md`
      and it is live in the model repository right now.

      The re-measured fp16 run puts Spanish at **7% of human expository documents** and 6%
      of literary at moderate or heavy, against a pre-registered bar of 5%, so `es.md`
      reads NOT SUPPORTED. The shipped `calibration.json` marks `es` calibrated, so the
      scorer hands out Spanish verdicts regardless, and that file is byte-identical to the
      one pinned in `crates/botest/models/default.toml` (sha256 215e9c34) and published on
      Hugging Face. A Spanish writer gets one document in fourteen flagged against a
      promise of one in twenty.

      It is not the model. Spanish document AUROC went **up**, 0.958 in round 10 to 0.976
      here, the best of the non-English languages after French and Italian; the held-out
      sets are the same documents and the same counts. Every other language's worst domain
      sits at 3-4%. What moved is the operating point: `es` ships light 0.0026, moderate
      0.0027, heavy 0.0036 - three levels within 0.001 of each other, so light and heavy
      are effectively one verdict.

      And those numbers come from no script in this repository. `calibrate.py` searches a
      grid from 0.05 upward; `fit_thresholds.py` derives light and heavy from a span
      floored at 0.05, so its moderate sits at least 0.025 above light. **None of the nine
      languages' triples is reproducible by either fitter**, and the calibration's own note
      ("refitted on human text from the same registers each language's gate measures, at a
      3% false-positive target") matches no tracked code. The operating point that decides
      every verdict the product gives was set by hand, outside the repo, which is the one
      thing this project says it does not do - and Spanish is where it went wrong. The note
      also describes fitting on "the same registers each language's gate measures", which
      is the thing `fit_thresholds.py` exists to avoid.

      Two ways forward, and the choice is a product decision rather than a measurement:
      refit the thresholds with `training/fit_thresholds.py` on validation humans scored
      through the Rust path, as its own docstring prescribes, then re-measure and see
      whether Spanish clears 5%; or run `eval/apply_gates.py` against this run, which sets
      `es` to `calibrated: false` and ships **eight** languages with Spanish refused by
      name. The second is honest immediately and loses a language; the first may keep it
      and costs a refit plus a re-measurement. Either way the published calibration and
      the manifest hash change, so the weights on Hugging Face need a new revision.

- [ ] **The source tree is still private.** The weights are public and the binary that
      fetches them is not, which is the one asymmetry left: the card points at scripts
      nobody can read yet.
- [ ] `EVAL.md` on the model repository: the per-language, per-family table measured on
      the fp16 weights that are actually published. The measurement is **done** - nine
      languages and 19 family sets, all 28 dumps declaring one model and calibration - and
      the aggregator assembles the document in one command. It refuses to write it while
      Spanish is judged and failing, which is the item above. The card says the table is
      not there yet rather than pointing at a file that does not exist, so nothing public
      is wrong in the meantime.
- [ ] **A Windows package has still never come out of a machine. A Linux one now has.**
      The Linux bundle exists: `dist/botest.tar.gz`, 10 MB, an ELF pie executable with its
      `.desktop` entry, icon and `nsh/app.json` beside it, built by the workflow's own
      steps in a container. It is **arm64 and not shippable** - this machine is arm, and
      getting it out needed an unstable target-feature flag (see the packaging item
      above). What it proves is the packaging path, which is what had never been
      demonstrated.

      Getting there took fixing three independent blockers in that job, each hidden behind
      the previous: the GTK version, the missing WebKitGTK and libsoup packages, and the
      arm64 fp16 kernels. All three are in CHANGELOG.md. The x86_64 Linux bundle and the
      Windows bundle are now plausible rather than hopeful, but neither has run: ci.yml
      packages all three targets on every push and uploads the artefacts, and that happens
      when this is pushed. The app job's `clippy -D warnings` was also run on Linux here
      and exits 0, so that step is not a surprise waiting to happen.
- [ ] **`nsh package --target linux` does not build from the lockfile.** The container
      log shows it updating the crates.io index and pulling `candle-core 0.11.1` in the
      step straight after a `cargo build --release --locked` that had just used 0.11.0.
      All three platform crates are in `app/Cargo.lock`, so the lock is not incomplete -
      the packager re-resolves anyway. On macOS it does not: the lock came back
      byte-identical and the bundle used the pinned version.

      Two consequences. The Linux and Windows bundles are built from whatever resolves at
      package time, so they are not reproducible and need not match the macOS one or the
      versions the gates were measured through - a pin in the lockfile does not survive
      packaging. And on arm64 Linux the re-resolved candle 0.11.1 does not compile at all:
      it builds gemm-f16's aarch64 fp16 kernels, which need the `fullfp16` target feature
      that `aarch64-unknown-linux-gnu` does not enable by default. x86_64 never reaches
      that code, which is why CI would not have shown it.

      Worth raising with nsh upstream, or working around by packaging from a pre-vendored
      tree. Until then the desktop bundle's dependency versions are not something this
      project controls, which sits badly beside a manifest that pins the model by sha256.

- [ ] **Sign the bundles with a developer identity.** macOS is ad hoc signed and Windows
      is not signed at all, so both warn. A Developer ID certificate and an Authenticode
      certificate are both purchases, not settings.

## Accuracy

- [ ] **mmBERT-base.** Nine languages share one small model's capacity and the symptom is
      measurable: adding register data in one round cost Italian 0.013 and Polish 0.017
      document AUROC while other languages improved. Estimated $85-110 of GPU.
- [ ] **English has no Claude measurement in the gate table** until the new 90-document
      set is scored against round 12.
- [ ] **Hard-negative mining** against the false-positive rate. The cheapest lever not yet
      pulled; essay-mill prose is the register to mine.

## Hygiene

- [x] **Score dumps record which model produced them.** Each dump opens with
      `# model=... calibration=...`, the five readers skip it, and `botest-eval` is built
      with it. The guard that matters is in `eval/make_eval_md.py`, which refuses to print
      a combined table whose languages were not all measured by the same model and
      calibration — and it earned its place immediately: German had been scored before the
      model directory's descriptor was regenerated, so it reported
      `mmbert-botest-v1-r12 @ abc32620dd4f` where every later language reported
      `botest-v1-r12 @ 16e00b5ba595`. Re-measured under the published identity it is
      bit-identical — 0.973 document AUROC, 0.903 TPR, 0.009 ECE, 0.983 sentence AUROC —
      so the weights demonstrably never changed, only the name written beside them. All
      nine reports now declare one model. The family dumps are checked the same way and
      need it more, because their catch rate is computed against a threshold borrowed from
      the language's human documents: a dump from another model would be scored against a
      number that was never its own.
- [ ] **Round 13** picks up three fixes already in the tree but never trained on: mirrors
      generated from train+val so calibration has generated text to fit against, extras
      split by group hash rather than forced into training, and the nine-language ship
      list.
