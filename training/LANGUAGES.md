# The languages round: sources, drops, and what each language will and will not claim

A language ships as supported only if it passes its own gates on its own frozen
held-out set. A language that fails ships as "not supported" and the tool says so in
one line instead of giving a level. This file is the source plan and the record of why
each language is in or out. Every source here was checked against the Hugging Face
API, the datasets server, or the archive.org metadata API on 2026-09-25; anything that
could not be confirmed is marked unverified and is not used for a false-positive claim.

## The rule that decides a source

Human text must be **datable before 2022**, per row or per snapshot, or it cannot serve
as human ground truth. The same rule that governs `DATING.md` governs this file: a
source whose dates cannot be verified may still be used for training, but never for a
false-positive number.

## Human sources, per language

| source | languages | dating | licence | how it is read |
|---|---|---|---|---|
| Wikipedia dumps of 2021 on archive.org, `{lang}wiki-2021MMDD-pages-articles` | all 16 | snapshot date in the item id and the filename | CC-BY-SA-3.0 | streamed over HTTP through bz2, stopped after N articles, never stored whole |
| Stack Exchange per-site dumps, `{es,pt,ru,ja}.stackoverflow.com` | es, pt, ru, ja | per-post `CreationDate`, hard-filtered `< 2022-01-01` | CC-BY-SA-4.0 | direct download, 7z, `Posts.xml` |
| MLSUM | de, es, fr, ru, tr | per-row `date` | research use, news copyright | JSONL off-hub (gitlab.lip6.fr), verified live |
| `community-datasets/id_newspapers_2018` | id | per-row `date` (2016-2018 observed) | CC-BY-4.0 | parquet, native |
| MultiEURLEX | es, pt, fr, de, it, pl, nl | chronological by construction: train 1958-2010, dev 2010-2012, test 2012-2016 | CC-BY-SA-4.0 | one tar.gz, fetched directly (the repo's loading script is not used) |
| `sedthh/gutenberg_multilang` | es, pt, fr, de, it, nl | per-row `issued`; the texts themselves are pre-1930 | MIT packaging, texts public domain | parquet, native |
| mC4 (`allenai/c4`) | all 15 non-English | per-row `timestamp`, observed 2017-09 to 2020-07 | ODC-BY | parquet, native, heavily filtered |
| `wikimedia/wikisource` | all 16 | authorship pre-1930, **snapshot 2023-12** | CC-BY-SA-3.0 | parquet, native |

Two of these carry a caveat that is written into the data rather than left in a head:

- **Wikisource** is transcription of public-domain writing, so the prose predates
  generated text by a century, but the snapshot is from 2023 and a page can have been
  edited since. It is training material. It is barred from false-positive claims, the
  same bar `DATING.md` already puts on `wiki_de` and the essay-mill prose.
- **mC4** has a real per-row timestamp, which is what makes it usable at all, but it is
  raw web crawl: the sampled URLs are largely search-engine spam. It enters only
  through a quality filter (length, sentence structure, boilerplate and duplicate
  removal), and it is labelled `web` rather than `forum`, because it is not forum
  writing and must not be reported as if it were.

## The register gap, stated plainly

Only **four** of the sixteen languages have a dated forum dump with per-post
timestamps: es, pt, ru, ja. For the other twelve there is no localized Stack Exchange
site (the `french`/`german`/`chinese`/`korean`/... Stack Exchange sites are
language-*learning* sites whose posts are in English) and no other forum dump with
verifiable dates that this project can download non-interactively.

That matters because of what already happened in English: round 4 had a 28% false
positive rate on forum posts purely because no forum writing had ever been in training,
and round 5 fixed it by adding that register. A language trained on encyclopaedia,
news and legal text alone should be expected to fail the same way on casual writing,
and its false-positive number will say nothing about the register where it would hurt
most.

So, for the twelve languages without a forum source:

1. filtered mC4 web text goes in as the informal-register substitute, labelled `web`;
2. the per-language table reports the false-positive rate per domain, and the `forum`
   row simply does not exist for them;
3. the README and the per-language table say that the casual register is unmeasured
   for those languages. No number is invented to fill the hole.

The same gap exists in English today, where the human side is arXiv, Stack Exchange and
essay-mill prose and there is no chat-register text at all.

## Per-language verdict

| lang | tier | sources beyond Wikipedia | forum register | verdict |
|---|---|---|---|---|
| es | 1 | Stack Overflow es, MLSUM, MultiEURLEX, Gutenberg | yes | run |
| pt | 1 | Stack Overflow pt, MultiEURLEX, Gutenberg | yes | run |
| fr | 1 | MLSUM, MultiEURLEX, Gutenberg (4183 texts) | no | run, register gap noted |
| de | 1 | MLSUM, MultiEURLEX, Gutenberg, existing 2026 generation | no | run, register gap noted |
| ru | 1 | Stack Overflow ru (the largest non-English dump), MLSUM, Wikisource 372k pages | yes | run |
| ja | 1 | Stack Overflow ja, mC4 | yes | run; needs segmentation without spaces |
| zh | 1 | Wikisource 265k pages, mC4 | no | run; needs segmentation without spaces |
| it | 2 | MultiEURLEX, Gutenberg (1104 texts) | no | run if budget remains |
| nl | 2 | MultiEURLEX, Gutenberg (1108 texts) | no | run if budget remains |
| pl | 2 | MultiEURLEX, super_eurlex | no | run if budget remains; legal text is formulaic, so it is a narrow slice |
| tr | 2 | MLSUM tr (249k dated articles) | no | run if budget remains |
| id | 2 | `id_newspapers_2018` (per-row dates, CC-BY-4.0) | no | run if budget remains |
| ko | 2 | KLUE, NSMC (snapshot dating only), mC4 | no | run if budget remains; dating is weaker than the rest |
| ar | 3 | Wikipedia and Wikisource only; `arabic_billion_words` has no licence and no dates | no | run only if tier 1 and 2 leave budget; expect it to fail its gates |
| hi | 3 | none that qualify: Wikisource is 0.4 MB, no Gutenberg texts, IndicCorpV2 is a 2022 crawl with no licence | no | **drop**, with the reason recorded here |

`hi` is dropped for lack of dated, register-diverse human text, not for lack of
interest, and not for the licence field alone (see the rejected-sources note). `ar` is kept in the plan but is expected to be Wikipedia-only, and a
Wikipedia-only language failing its false-positive gate is the likely outcome; if it
fails it ships as not supported, which is the honest result rather than a wasted round.

## Sources rejected, and why

- `wikimedia/wikipedia` and `graelo/wikipedia`: their only snapshots are 2023, which
  cannot serve as pre-2022 human text.
- `legacy-datasets/wikipedia` `20220301.*`: inside 2022, so outside the rule, even
  though it is convenient parquet.
- `google/wiki40b`: parquet, every target language, but nothing in the repository
  establishes a snapshot date; its `version_id` is a hash rather than a MediaWiki
  revision id, so the date cannot be verified from the data.
- `intfloat/multilingual_cc_news`, `arabic_billion_words`, `ai4bharat/IndicCorpV2`:
  no licence declared on the card. **Overruled by Frane on 2026-10-06: a missing licence
  line on a dataset card is not on its own a reason to reject a source.** Dating is still
  required, and a source still cannot support a false-positive claim unless its rows can
  be dated. These three stay out for the other reasons already recorded against them
  (IndicCorpV2 is a 2022 crawl), not for the missing card field.
- `csebuetnlp/xlsum`: CC-BY-NC-SA, non-commercial.
- Zhihu and other post-2022 scrapes: they can contain generated text by construction.
- OSCAR-2109 and the ROOTS wikisource mirrors: gated, so not downloadable
  non-interactively.

## Generated side

Per language: mirrors and polished pairs from the 2026 open-weights families through
the HF router, the same prompt shapes as English, with the instructions written in the
language itself (`prompts/<lang>.yaml`, one file per language, no code change). Splice
documents in both directions are derived locally and cost nothing. The frozen held-out
set per language uses generator families that produced no training data for that
language and the held-out prompt wording.

## Gates, per language

Identical to English, measured on that language's own frozen held-out set:

- document AUROC >= 0.93
- human false positives <= 5% in every domain, reported per domain and never averaged
- sentence ECE < 0.1
- spliced documents: the inserted run stands out in >= 80% of documents, both directions

A language that misses one of these ships as not supported. The table is published for
every language, including the ones that fail.

## Budget

The $95 cap covered the languages round and rounds 8 and 9. **Raised by Frane on
2026-10-06** to cover the casual and correspondence registers: the generated side is
estimated at $13 at the rate this project actually pays ($0.67 per thousand documents,
measured on the social and mail modes, not extrapolated). Every run still prints an
estimate before it spends and stops at its own cap.

## Scope for the first release

Thirteen languages: English, German, Spanish, French, Portuguese, Russian, Japanese,
Chinese, Italian, Dutch, Polish, Turkish, Indonesian. Each ships supported or not
supported on its own gates, and the table is published either way.

Korean and Arabic are **deferred until after the first release**, decided 2026-09-30.
Neither has any data built, both would need generation from scratch, and the budget left
is better spent making the thirteen that exist work than starting two more. They are not
cancelled; they are the first things to add once there is a release to add them to.

## Adding a language

Everything a language needs is data and a prompt file; no code changes.

1. **Prompts.** Write `training/prompts/<lang>.yaml`, in the language itself, following
   `training/prompts/README.md`. `uv run --with pytest pytest tests/test_prompts.py`
   checks the shape, the placeholders, that the held-out wording differs from the
   training wording, and that the file is not the English one in disguise.
2. **Sources.** Add loaders to `training/src/botest_training/sources.py` if the language
   needs one that does not exist yet, and list the language in `lang_dry.LANG_SOURCES`
   in the order you want them drawn. Every human source must be datable before 2022,
   per row or per snapshot, and the entry in `SOURCES` records how.
3. **Estimate before spending.** `uv run lang_dry.py --langs <lang>` prints what the
   generation would cost from real rows of your sources. Post it before running.
4. **Probe.** `uv run lang_probe.py --langs <lang>` asks each generator for one text in
   the language, for a few cents. A model that answers in the wrong language is dropped
   for that language rather than paid 3000 times.
5. **Build.** `uv run make_lang_configs.py --langs <lang>` writes the two configs, and
   `./run_lang.sh <lang>` builds human rows, generated mirrors and polished pairs,
   spliced documents in both directions, and the language's own frozen held-out set.
   `DRY=1 ./run_lang.sh <lang>` prints the counts and costs and spends nothing.
6. **Train and calibrate** with the joint round, then run the gates:
   `eval/round.sh <round>` for the shared sets, and `eval/gates_langs.sh <model dir>`
   for the per-language tables. That script takes its language list from the model's own
   `model.toml` and holds a lock, so two runs cannot share an output file - which has
   happened, and interleaved rows from two writers read exactly like a truncated dump.
   The gates are the same for every language: document AUROC >= 0.93, human false
   positives <= 5% in every domain, sentence ECE < 0.1, splice localisation >= 80% in
   both directions.
7. **Floors.** A language written without spaces between words needs its own
   `min_words_for_model` and `min_sentence_words` in the calibration, because word
   counting follows UAX #29 and makes every Han character a word.
8. **Ship or do not.** `eval/apply_gates.py <reports dir> <calibration.json>` reads the
   verdict column out of the gate tables and writes the `calibrated` flags from it, so
   the shipped file follows the measurements instead of following whoever last edited
   the JSON. Without `--write` it prints what it would change. A language with no report
   is set to false: not measured is not the same as measured and passing. A language that
   fails stays `calibrated: false`, the tool says "no assessment" for it in one line, and
   the table is published with the failing numbers in it.
