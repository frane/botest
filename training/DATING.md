# Provenance of the human side

A corpus counts as human only with a date range and an argument for it. Generated
text entered public corpora from late 2022 on, so a human sample that reaches past
that date may contain generated writing, and a false positive measured on it may be
a true positive. Every source below states how its rows are dated and how strong
that claim is.

| source | used for | dating | how verified | counts as human |
|---|---|---|---|---|
| gutenberg_en, gutenberg_de | training, mining | books published before 1929 | public-domain status by publication date | yes |
| federal_register | training, mining | 2010 to 2021 | the API query filters on publication date, per row | yes |
| eurlex_en, eurlex_de | training, mining | EU acts up to 2019 | dataset covers acts to 2019 | yes |
| arxiv_2021 | held-out eval | submissions up to 2021 | dataset is built from the 2021 arXiv dump | yes |
| stackexchange_pre2022 | held-out eval | posts created before 2022 | each row carries a `created` timestamp and the loader filters on it | yes |
| hc3 | training | human answers predate ChatGPT, collected December 2022 | the dataset pairs pre-existing human answers with new model answers | yes |
| mage | training | human side collected before 2023 from pre-existing corpora | dataset construction | yes |
| wiki_de | training, mining | 2023-11 snapshot, lead paragraphs | no per-row date; most lead paragraphs are older, some are not | no, treat as unverified |
| raid | training | mixes pre- and post-2022 human text (2023 abstracts seen) | no usable per-row date | no, treat as unverified |
| ivypanda_essays | held-out eval | unknown; dump uploaded 2023-01 | no per-row dates | no, reported separately |
| fixtures human side | eval | see fixtures/README.md, all pre-2022 public domain | per source | yes |

Consequences, applied:

- The held-out human false-positive numbers are reported per source, and the two
  unverified sources are never folded into a headline figure.
- `wiki_de` and `raid` human rows stay in training, where a stray generated row is a
  label error rather than a false claim, and they are excluded from any measurement
  of false positives on human text.
- A new human source without a dating argument does not enter this table, and a
  source that loses its argument moves to the unverified rows rather than being
  quietly dropped.
