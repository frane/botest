# Changelog

## Unreleased

- Round 17 is the default model (`fbandov/botest` at `fa23078`, calibration `v1-r17`);
  `botest model fetch` pulls it.
- The report gains `doc.ai_likelihood` (0-1) and the app shows it as "AI likelihood 84%":
  of the texts with this score and length in a fit set held out of every test set, half
  human and half generated, the share that were generated. Tables per calibration in
  `calibration/confidence-*.json`, fitted by `eval/realuse/fit_confidence.py`.
- A text reads at its strongest passage, not only at its average: one strongly generated
  paragraph in an otherwise plain email now colours the email and is marked on the page.
- An uncoloured text under 60 words reads "Too short to judge" instead of human.
- A three-colour grade for the whole text and for passages, in all nine languages: none
  (human, touched or lightly edited), orange (polished: a model reworked 20% or more of the
  words) and red (generated). The report gains `doc.grade_score` (the head's mean expected
  level, 0-3, unsquashed), `doc.grade`, `doc.ai_share` and `doc.polished_share` (words in
  red and orange passages), and `passages[]`: runs of three to five sentences inside a
  paragraph, each scored on its own, with byte offsets and a grade. Cuts are fitted per
  language on half of held-out groups (`eval/levels/fit_colours.py`, at most 3% of human
  rows coloured) and apply to `v1-r12-refit` only (`calibration/grade-r12.json`). Held
  out: whole texts are right 66-77% balanced over the three colours against 33% chance,
  generated text red 76-92%, polished caught 27-69% (English lowest), human or lightly
  edited coloured 2.4-6.9%. On held-out texts with a generated run inside a human text or
  the reverse (`eval/levels/build_mixed.py`), 67% of generated passages get a colour and
  3.5-4.2% of human ones do; the AI share reads low (21% shown where 34% is true). A text
  is never graded cleaner than its passages (red when red passages hold half its words):
  red on texts 75% or more generated rose from 56% to 77% (`eval/levels/text_check.py`).
  Grading passages from the full-document pass instead was measured and rejected: it
  matches a whole-text verdict but separates generated from human passages worse (AUROC
  0.83 against 0.90 scored alone) and colours half the human passages inside generated
  text. Light edits stay uncoloured: the model reads them as human. Test sets are rebuilt
  from the held-out splits by `eval/levels/build_fixture.py` and `build_mixed.py` (fixed
  seeds) and are not committed.
- Round 15 trained on passages instead of sentences (same-subject generated passages of 2-8 sentences, and short single-label crops) and missed its main bar: sliding-window passage marking 0.862 against round 12's 0.865, needing 0.90. Round 12 keeps shipping; the record is `eval/PREREGISTERED_R15.md`, the measurements `eval/chunk/`, the fixture is rebuilt by `eval/chunk/build_mirror.py`.

- Rounds 13 and 14 tried to make sentence marking follow co-written text: round 13 with
  same-topic training splices, round 14 with mmBERT-base on round 12's data. Neither moved
  localisation (`eval/PREREGISTERED_R13.md`, `eval/PREREGISTERED_R14.md`); round 12 keeps
  shipping. Marking finds model-written passages (0.85 on same-topic inserted passages), not
  light polishing of single sentences. `train.py --max-hours` stops and saves before a job
  timeout; `launch_round.sh` passes `BOTEST_BASE`.

- Measured why every marked sentence reads the same, and did not paper over it. On the
  same-topic splice fixture the generated and human sentence score distributions overlap
  almost completely - medians 0.00867 and 0.00712, 945 and 2229 sentences - so the gap the
  marks are drawn from is 0.0016 wide. `sentence_thresholds` was fitted on 25,535 human
  validation sentences at the rule its own doc comment pre-registers and then deliberately
  left unwritten, because the fitted cuts land within 0.00001 of each other in five of nine
  languages. Three intensities on a sentence are not supportable by this signal. The
  document verdict is unaffected and unchanged.
- `botest-eval --dump-data-sentences` writes one unrounded row per judged sentence of a
  `--data` run, which is what fitting or refuting a sentence operating point needs;
  `--dump-sentences` still covers the splice fixtures alone.


- The window no longer prints a number beside a sentence. It showed `1.00 strongly` on
  every marked passage, which reads as a measurement and is not one: the document score
  is measured and published, a sentence's is not. `LIMITATIONS.md` has put sentence AUROC
  on co-written text at 0.610 since October; re-measured on this round against the
  same-topic fixture it is **0.629**, against a 0.85 bar. The gate that passes is the one
  run on `fixtures/splice`, where the inserted passage shares a median 2% of its content
  words with the host - it measures noticing a change of subject. The level word stays,
  the number goes, and the scoring column now says in one line what the marks are worth,
  where the marks are read rather than only in a file nobody opens.

  What was not wrong: the sentence scorer is not degenerate. On co-written text it gives
  51 distinct scores across 209 sentences and spreads them over all four levels. A real
  email came out uniformly `strongly` because that email is uniformly machine-written.

- The detector no longer passes judgement on things nobody wrote. A real forwarded email
  put 62 marks on screen, 26 of them on a fax number, a phone number, an address, a URL,
  the commercial-register line, the board-of-management list and the quoted headers of
  the message below. It had to: those segments cleared the word floor, so they were
  scored, and the scorer had no way to say "this is not writing". A sentence is now
  judged only if it is prose, decided structurally - letters against characters, a short
  list of the keys mail clients put at the top of a quoted message, an address or a link
  with nothing else around it, a label and a colon in something that never ends the way a
  sentence ends. The same email now carries 39 marks and none of them is furniture.

  The rules are deliberately one-sided. Dropping a real sentence costs one mark in a
  document that has others; keeping a phone number invents a verdict about a phone
  number, and this tool's whole claim is that it does not do that.

  Measured before claiming it, on the frozen German held-out set across all five domains:
  430 of 437 documents score identically, the seven that move do so by at most 0.0002,
  and the per-domain human false-positive counts are unchanged in every domain - 2/87
  expository, 0/83 legal, 1/82 literary, 2/87 news, 2/82 web, before and after. Published
  prose has no mail furniture in it, which is exactly why this was never visible from the
  gates.

- The desktop window scored a text and then did not show the answer. Three faults, all of
  them the same decision taken three times - that the window should have no controls,
  because a spell checker does not ask to be run.
  - The marked view was gated on the reader not editing, and editing only ever cleared
    when the text field lost focus. Pasting a text leaves the caret in the text field, so
    the model ran, the verdict landed, and the editor stayed on screen with nothing in it
    to say so. The result was correct and invisible. A result now ends the edit, unless
    the text moved on while the model was running.
  - Clicking the text put it back into editing and discarded the verdict. That was meant
    as "you leave the marks by doing the thing you wanted to do", and in use it meant any
    click - to select a sentence, to put the caret somewhere, to read - threw the answer
    away. A click off a mark now drops the selection and nothing else.
  - There was no way to ask for a check. When the automatic one did not fire there was
    nothing to press, no way to run it again, and no way to get back to the text. The
    check is a button that floats over the text now, where the eye already is once a text
    has been pasted, and it says what it is waiting for rather than sitting dead when the
    text is too short. Leaving the marks is a rare, deliberate act, so it lives in the
    scoring column beside the result it replaces. The automatic check on a pause in
    typing stays; these are the handles. A bar across the top was tried first and was the
    wrong shape: 52 points of height on every screen, permanently, for one control wanted
    at one moment.
  - The window's state had no tests, which is why none of this was caught: `cargo test`
    in `app/` ran zero tests and reported success. The two conditions behind all three
    faults are functions now, with tests, and both workflows run them.

- A long check said nothing while it ran. The skeleton that stands in for the text was
  motionless for the four seconds an eight-hundred-word document takes, which reads as a
  hang - and the first thing a reader assumes about a detector that goes quiet is that it
  is waiting on a server. It now says what it is doing, and says something different the
  longer it takes. None of the lines is a progress bar: the model scores a document in
  one pass and cannot know how far through it is.

- The window and the command line now resolve the same inference stack. `app/` is a
  separate workspace with its own lockfile, both declare `candle-core = "0.11"`, and the
  two resolved it independently: the app had drifted to 0.11.1 while every published
  number was measured through 0.11.0. Nothing had gone visibly wrong, and that is the
  point - a detector whose desktop build runs a different matmul library than the one its
  gates were measured on has no way to notice. The app's lock is pinned back to the
  measured version, and it builds, lints and packages there.

- The Linux desktop job could not have worked, for three independent reasons, each hidden
  behind the one before it - which is the ordinary shape of a job that has never run. It
  now builds, and a Linux bundle exists for the first time: 10 MB, with its `.desktop`
  entry and icon beside the binary.
  - It pinned ubuntu-22.04 so the bundle would stay portable back to the oldest glibc it
    was linked against: sound reasoning about a build that never happens, because
    `gdk4-sys` 0.11.5 requires `gtk4 >= 4.14` and 22.04 ships 4.6.9. pkg-config exits 1
    and the build stops before the linker. It is ubuntu-24.04 now, and the glibc floor
    that buys (2.39) is written in the workflow rather than left to be discovered.
  - `libgtk-4-dev` was the only toolkit package installed, and nsh's Linux runner also
    pulls `javascriptcore6-sys` and `soup3-sys`. Both build scripts fail without
    `javascriptcoregtk-6.0 >= 2.40` and `libsoup-3.0`, and the packager stops at "error
    building the Linux runner of botest-app failed".
  - On arm64 only, and so not on any runner CI uses, the packager re-resolves past the
    lockfile into a candle that compiles gemm-f16's aarch64 fp16 kernels, which the
    `aarch64-unknown-linux-gnu` target does not enable. Getting a bundle out of this
    machine needed `-C target-feature=+fullfp16`, a name rustc 1.99.1 calls unknown and
    unstable while forwarding it to LLVM, where it is the real one. That makes the arm64
    bundle a demonstration and not a shippable artefact; the re-resolution itself is
    recorded in TODO.md, because a bundle that ignores its lockfile is not reproducible.
  All three were found by running the job's own steps in a container, which is the only
  way to find them without pushing a tag.
- A published table cannot say a language is not supported beside a sentence saying the
  tool scores it. `eval/make_eval_md.py` reads the verdict from the gate report and the
  judged list from the calibration the scorer loads at run time, and now refuses when they
  disagree, naming the language and printing its gate row. This is not hypothetical: it
  refused the first table it was asked to assemble.

- Windows is a platform this project builds on, not one it names. The release workflow
  listed a Windows target and no job had ever run it, so the Windows package would first
  have been attempted at the moment a tag was pushed. `cargo test`, `cargo clippy` and
  the desktop package now run on windows-latest on every push, and the packages for all
  three platforms are uploaded as artefacts, which also means one can be handed to
  somebody without cutting a release. Three things were already wrong and are fixed:
  - `botest model install` needed a privilege Windows does not give an ordinary account.
    `symlink_dir` fails with `ERROR_PRIVILEGE_NOT_HELD` unless Developer Mode is on, so
    the install would have worked for whoever built it and failed for everyone else.
    Where a link cannot be made the path is written to a file the commands read the same
    way, and whichever of the two is written deletes the other, because two pointers that
    can disagree is how the window came to be scoring with one model under another's
    calibration. Both halves are tested, the refusal injected rather than hoped for.
  - the cache fell back to the working directory when `HOME` was unset, which it usually
    is on Windows: the model would be downloaded again from every folder a terminal
    happened to be in. It is `LOCALAPPDATA`, then `USERPROFILE`, then - still - the
    working directory, which is now the fourth answer rather than the second.
  - a line ending is not a byte offset. A report's spans and hits count bytes into the
    file as it is, and a file written on Windows has `\r\n`; a test now checks that the
    same text scores the same level, marks the same sentences, and that every offset
    still slices the text it claims, on a file the platform wrote.
- Clippy runs on Windows as well as Linux, because the code that differs per platform is
  the code the developer's machine never compiles. It immediately found a dead function
  in the window crate that only exists off macOS, and two lints in the fetch and install
  paths written the same day.
- The desktop job's `cargo test --release` ran zero tests and reported success, because
  the app workspace holds the window and the window's logic is tested in the main
  workspace. It builds what it is about to package instead, and says why.
- CI's model cache key hashed `crates/botest/models/placeholder.toml`, a file that no
  longer exists.
- The weights are public. `fbandov/botest` on Hugging Face, fetched and verified from an
  empty cache with no credentials: five files, every hash checked, and the fetched copy
  scores. `model fetch` also sends an `HF_TOKEN` when one is in the environment, and a
  401 now says the repository is private and names `botest model install` instead of
  printing a status code.
- Score dumps name the model and the calibration that produced them, in the file that
  holds the scores. Four separate wrong numbers in this project came from comparing two
  dumps as if they were one run, and the guard is in `eval/make_eval_md.py`: it refuses
  to assemble a published table whose languages were not all measured by the same model
  and the same calibration. It caught one the hour it was written: German had been scored
  before the model directory's descriptor was regenerated and reported a different name
  and revision for the same weights. Re-measured, it came back bit-identical - 0.973
  document AUROC, 0.903 TPR, 0.009 ECE, 0.983 sentence AUROC - which is what the file
  dates said should happen and is now a checked fact rather than an inference.
  The per-family dumps are held to the same standard, and they need it more than the
  per-language ones: a family set is generated text only, so its catch rate is computed
  against a threshold borrowed from the language's human documents. A family dump from
  another model would be measured against a number that was never its own, and no cell in
  the table would look wrong. The aggregator reads each family dump's own header, falls
  back to the report the same invocation wrote beside it, and refuses a dump that can be
  attributed to neither.
- `eval/gates_families.sh` measures the catch rate per generator family on the frozen
  per-family held-out sets, and `eval/make_eval_md.py` assembles the model repository's
  `EVAL.md` from one gate run. The per-family numbers had been produced by hand outside
  the repository, which is the definition of a number nobody else can reproduce.
- The model has a published home and the binary fetches it. `botest model fetch` pulled a
  third-party English-only ONNX stand-in: a stranger installed the tool, ran the command
  it tells them to run, and got a different detector than the one this project measures,
  with nothing saying so. The manifest now describes the trained weights, pinned by
  commit with a sha256 per file, and an unpublished manifest **refuses** rather than
  substituting anything. `training/make_manifest.py` generates it from a model directory,
  so the hashes, the language list and the calibration version are read from the files
  rather than typed.
- `model.toml` is the download manifest and the descriptor the scorer loads, one file.
  They cannot drift apart because they are the same bytes, which is also why `model.toml`
  is never in its own file list.
- `botest model install <dir>` takes a local model directory, verifies every file against
  the manifest and copies it into the cache. It replaces pointing a symlink at a build
  directory by hand - which is how the window came to be scoring with round 9 while being
  fed round 11's calibration for a day.
- The download path has tests. It could not be tested by running it, so the tests stand a
  server on 127.0.0.1 serving the real URL layout: a cold cache ends up complete, a wrong
  byte is refused rather than installed, a 404 says the manifest is stale rather than
  printing a status code, and a second run downloads nothing.
- fp16 weights ship. 281 MB instead of 563 MB, measured against f32 on 400 held-out
  German documents: maximum score difference 0.0025, 338 of 400 identical, and not one
  document changes its level at any of the three thresholds.
- The desktop application is a native window rather than a web view in a frame. `app/`
  is built with nsh against the platform's own widgets; `desktop/src-tauri` is gone and
  its logic lives in `crates/botest/src/app.rs`, where it is tested without a window.

- The evaluation binary measures every language in the data. It had `["en", "de"]`
  written into six places - the sentence table, the document AUROC line, the rules
  digest, the polished passes, the fixture loader and the splice loader - from when two
  languages was all there was. Every other language printed `n/a`, and the gap was
  being filled by hand outside the repository, which is the definition of a number
  nobody else can reproduce. It now takes the language list from the data, prints a row
  per language, and computes TPR at 5% FPR itself, with the threshold taken from that
  language's own human documents.
- Language detection no longer depends on having word lists. It counted stop words from
  the rule files, so it could only recognise a language somebody had written a full rule
  set for - English and German. Spanish text came back as unidentified while Spanish was
  passing its gates: the tool refused to judge a language it had been trained on and
  calibrated for, which makes "supported" mean nothing. It now uses `whatlang`, still
  answering "not identified" rather than guessing when the verdict is unreliable. Measured
  per language on held-out human text, and the evaluation prints that table every round,
  because a language the guesser cannot name is not reachable by anyone who does not pass
  `--lang`.
- The false-positive bar is part of the verdict rather than a sentence under the table.
  It is taken over the domains whose rows can be dated, and the domains whose dates cannot
  be verified are printed with their rates and named as excluded - which is what
  training/DATING.md already committed to, applied in the code that decides support
  instead of in prose beside it.
- TPR at a fixed false-positive rate is chosen by what the threshold achieves, not by
  rank. Taking the score of the 95th-percentile human document and counting everything at
  or above it breaks when scores saturate, and on the multilingual model they do: 98.6% of
  Spanish human documents score exactly 0.000, so that threshold flagged every document
  and reported a true-positive rate of 1.000 at a real false-positive rate of 1.000. The
  threshold is now the lowest one whose measured rate is within target, sitting strictly
  above a human score, and the tables print the achieved rate and the threshold beside
  the result so the claim can be checked. `eval/tpr_at_fpr.py` uses the same definition.
- The gate table contains the gate that decides support. It printed sentence ECE and
  sentence AUROC while document AUROC sat in a sentence of prose above it; it now prints
  document AUROC against its bar, TPR at 5% FPR, both sentence gates and a verdict
  column. A gate with no measurement reads NOT SUPPORTED, because not measured and
  measured-and-passing are not the same thing.
- `eval/apply_gates.py` writes the `calibrated` flags from the gate reports. Whether a
  language ships was being decided by editing a JSON file by hand, which is how a
  language that misses its document AUROC keeps its flag and carries on handing out
  levels. A language with no report is set to false.
- Polished text is no longer dropped from an evaluation. `--data` runs filtered out every
  row labelled `polished` - human text a model rewrote, the hardest positive class there
  is. It is now held aside from the gate slice, so rounds stay comparable, and reported
  as its own table: the share caught at the same threshold.
- `eval/gates_langs.sh` runs the per-language gates one at a time, under a lock, with the
  language list taken from the model's own manifest. Two copies of an earlier driver had
  been writing to the same dumps: the interleaved rows read exactly like a truncated
  file, and the numbers taken from them were wrong in a way that looked like a crash.
- `training/make_joint.py` builds the multilingual training set. Round 8's was assembled
  by a shell one-liner that existed only in a terminal, so the corpus behind the model
  could not be rebuilt. The script reproduces it exactly, refuses to read a held-out
  directory, and fails if a document appears in both a training and an evaluation split.
- The line you get when a language is not assessed names that language. It used to say
  only which languages were supported, which leaves a reader unable to tell a correct
  refusal from a detector that guessed their language wrong - and the second is the one
  worth complaining about. It now reads "This version does not assess German.
  Supported: English." A code with no English name is printed as a code rather than
  guessed at. The list of supported languages is sorted by the name shown rather than by
  the code behind it, and joins as "English, German and Spanish" instead of putting an
  "and" between every pair.
- The release workflow builds all three deliveries. Command-line binaries for five
  targets, desktop bundles for four, and the hosted image, which it starts and checks
  answers `/health` and refuses an oversized body. It pushes to no registry. The desktop
  bundles are unsigned and the release notes say so.

- Renamed to **botest** (formerly bloat-clearing). Crates, binary, environment
  variables (`BOTEST_*`), the model cache directory and the MCP server name all
  follow. Older commit messages and evaluation files keep the former name where it
  is part of the record.
- The tool is a detector. `rerank` was removed from the CLI, the HTTP server, the
  MCP server and the core: the self-correction experiment (eval/selfcorrection)
  showed that selecting on our own score moves our score and neither independent
  detector, so shipping it would have made this a humanizer. Spans are described as
  sentences that read as generated, never as a list to rewrite, and `gate` is a
  data-hygiene check.
- Surface attacks stopped costing anything. Typos, whitespace, synonym swaps,
  homoglyphs and invisible characters used to cost the detector 5.2 points of recall;
  after training on perturbed documents they cost 0.1. Clean recall is within half a
  point of where it was, and the attacked and clean numbers are now the same number.
  Round 6 tried this with 35% of documents perturbed and lost 1.3 points of clean
  recall, which missed its pre-registered bar; round 7 at 20% passes every bar.
- The shipped model runs in f32. Q8_0 moved round 7's scores by 0.071 against a bound
  of 0.05 even with the whole feed-forward exempted, and the only exception list that
  cleared the bound left one matrix quantised out of the whole model. How sensitive a
  trained model is to that rounding turns out to be a property of its weights, so the
  list is measured per model by `parity/choose_f32_layers.sh` and recorded.
- A language may set its own length floors. Word counting follows UAX #29, which makes
  every Han character a word, so thirty words of Chinese is one sentence rather than a
  document.
- No verdict without a calibration. A language with no fitted calibration, or a text
  with fewer than 30 words in sentences long enough to score, returns `score`, `level`
  and `confidence` as null with `assessable: false` and one sentence in `reason`, in
  the CLI, the HTTP server and the MCP server alike; `gate` refuses such a text
  instead of passing it. A missing level is not a clean level.
- Fragments are never marked on their own. A sentence under five words is folded into
  its neighbour inside the same paragraph, heading or list item for scoring; one that
  stands alone gets no level and no span. The rule layer still sees every sentence, so
  signals that depend on fragments keep firing.
- The README no longer runs through `botest gate` in CI. With the trained model it
  fails at 1.00, and so does every other document in this repository: they are written
  by a model. The only way to make them pass would be to disguise the writing, which is
  the one thing this project must not do. The gate is exercised on the fixtures instead.
- Inference-time normalisation: NFKC, invisible format characters, confusables
  folded to Latin, odd spacing collapsed, with offsets mapped back so spans still
  point into the caller's text.
