# Fixtures

Small, hand-assembled paragraphs for tests and the smoke eval in `eval/`. This is not a benchmark. The set is too small to support any accuracy claim, and the people who wrote the rules also picked the texts.

## human/

Paragraphs written by people before 2022, all public domain. `build_human.py` rebuilds both files from the sources below with a deterministic selection (60 to 180 words, little dialogue, even stride through each text).

| file | domain | source | count |
|---|---|---|---|
| en.jsonl | essay | Jerome K. Jerome, *The Idle Thoughts of an Idle Fellow* (1886), Gutenberg #849 | 8 |
| en.jsonl | essay | G. K. Chesterton, *Tremendous Trifles* (1909), Gutenberg #8092 | 8 |
| en.jsonl | essay | Henry David Thoreau, *Walden* (1854), Gutenberg #205 | 8 |
| en.jsonl | fiction | F. Scott Fitzgerald, *The Great Gatsby* (1925), Gutenberg #64317 | 6 |
| en.jsonl | expository | E. M. Berens, *Myths and Legends of Ancient Greece and Rome* (1880), Gutenberg #22381 | 6 |
| en.jsonl | legal | Federal Register rule abstracts, March 2016 | 14 |
| de.jsonl | fiction | Franz Kafka, *Die Verwandlung* (1915), Gutenberg #22367 | 8 |
| de.jsonl | fiction | Theodor Fontane, *Effi Briest* (1896), Gutenberg #5323 | 8 |
| de.jsonl | fiction | Thomas Mann, *Buddenbrooks* (1901), Gutenberg #34811 | 8 |
| de.jsonl | legal | Grundgesetz, articles up to 40 (amtliches Werk, § 5 UrhG) | 10 |

## llm/

Paragraphs generated for this repository on 2026-09-22. Each prompt in `prompts.jsonl` asks for one paragraph in the same domain and on a topic close to a human paragraph. The prompts went to three models round-robin (`prompts_<model>.jsonl`), each running as a Claude Code subagent told to answer the way it would answer a user in chat, with no instruction to imitate or avoid any style. `out_<model>.jsonl` holds the raw answers and `assemble.py` builds `en.jsonl` and `de.jsonl` from them.

| model | paragraphs |
|---|---|
| claude-haiku-4-5-20251001 | 28 |
| claude-sonnet-5 | 28 |
| claude-opus-5 | 28 |

Every row records its model, date and prompt.

## polished/

Human paragraphs (every fourth from each language, 22 in all) and a model's revision of each. Two passes, both by claude-sonnet-5 on 2026-09-22:

- `polish`: "Please polish this paragraph to improve clarity and flow. Keep the meaning and the language."
- `rewrite`: "Rewrite this paragraph in clear, modern prose for today's readers. Keep the meaning and the language."

`pairs.jsonl` holds both texts, the pass, and the edit ratios computed by `botest-eval --write-pairs` with the same code as `botest diff`: word-level Levenshtein ratio, character-level Levenshtein ratio and Jaccard distance over word sets.

## Held-out fixtures not in the repository

`levels/`, `levels_mixed/`, `mirror_passages/`, `splice_ontopic/` and the `splice/` files
other than English and German are built from the held-out test sets, which include web and
forum text whose licences this repository has not cleared. They are kept in the private
work repo instead, pinned by revision and sha256 in `heldout.lock`:

    uv run fixtures/fetch.py            # fetch what is missing, verify everything
    uv run fixtures/fetch.py --check    # verify what is on disk

The round 16 and 17 results in `eval/PREREGISTERED_R16.md` and `eval/PREREGISTERED_R17.md`
were measured on exactly these bytes. Reading them needs a Hugging Face token with access
to that repo. `eval/levels/build_fixture.py` and `build_mixed.py` rebuild them from
`training/runs/`, which is not in the repository either.
