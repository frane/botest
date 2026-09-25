# Over-represented 3-grams in generated text (en)

From `training/runs/v1/data_round5/train.jsonl`: 20000 generated and 20000 human documents, document frequency, add-0.5 smoothing, phrases in at least 25 documents of one side.

This is a description of the data, not a filter and not a target. Writing away
from this list is what a humanizer does, and this project does not build one.

| phrase | generated docs | human docs | log odds |
|---|---|---|---|
| important implications for | 235 | 0 | +6.15 |
| a novel by | 235 | 0 | +6.15 |
| on several benchmark | 229 | 0 | +6.13 |
| several benchmark datasets | 226 | 0 | +6.12 |
| insights into the | 213 | 0 | +6.06 |
| accuracy and efficiency | 177 | 0 | +5.87 |
| the novel follows | 172 | 0 | +5.84 |
| young woman named | 145 | 0 | +5.67 |
| has important implications | 143 | 0 | +5.66 |
| delves deeper into | 137 | 0 | +5.62 |
| a web of | 122 | 0 | +5.50 |
| novel follows the | 117 | 0 | +5.46 |
| to terms with | 115 | 0 | +5.44 |
| uncover the truth | 114 | 0 | +5.43 |
| on a journey | 114 | 0 | +5.43 |
| stаtе оf thе [*] | 112 | 0 | +5.42 |
| оf thе аrt [*] | 111 | 0 | +5.41 |
| paper provides a | 110 | 0 | +5.40 |
| explores themes of | 110 | 0 | +5.40 |
| overall this paper | 109 | 0 | +5.39 |
| across member states | 109 | 0 | +5.39 |
| come to terms | 108 | 0 | +5.38 |
| follows the life | 107 | 0 | +5.37 |
| novel is set | 104 | 0 | +5.34 |
| our method outperforms | 102 | 0 | +5.32 |
| this academic paper | 101 | 0 | +5.31 |
| overall our work | 100 | 0 | +5.30 |
| novel written by | 100 | 0 | +5.30 |
| is struggling to | 100 | 0 | +5.30 |
| any other questions | 99 | 0 | +5.29 |
| the following is | 96 | 0 | +5.26 |
| the abstract for | 96 | 0 | +5.26 |
| have important implications | 94 | 0 | +5.24 |
| eu no of | 93 | 0 | +5.23 |
| the strengths of | 90 | 0 | +5.20 |
| following is the | 87 | 0 | +5.16 |
| compared to state | 87 | 0 | +5.16 |
| story follows the | 86 | 0 | +5.15 |
| is a gripping | 86 | 0 | +5.15 |
| regulation eu of | 85 | 0 | +5.14 |

[*] 2 of these mix scripts: they are ordinary phrases with Latin letters swapped for lookalikes from another alphabet, which is how the adversarial rows in the training data are built. They read as normal words and are not. The detector normalises them away before scoring; they show up here because this script does not.
