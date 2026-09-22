# Stage 1 decision gate

The question from the spec: does rerank with the placeholder raise blind human preference on a small candidate set without hurting quality? A yes starts slice 2 (training). A no means the model is not the bottleneck, and we stop before spending on one.

1. `prompts.jsonl` holds 20 everyday English writing tasks.
2. `cand_1.jsonl` to `cand_5.jsonl` hold five independent answers to each, one Claude Code subagent run per file (claude-sonnet-5, 2026-09-22, told to answer as it would in chat).
3. `build_pairs.py` reranks the five answers with the release binary and pairs the winner with the first answer, which stands for what an agent ships without reranking. Prompts where the first answer already wins drop out. Left and right are shuffled with a fixed seed, and the key stays in `pairs.jsonl`.
4. A person rates the pairs blind on the Blind Pairs page. Nobody who has seen the key rates.
5. `unblind.py` applies the key and prints the decision.

First run: 13 pairs out of 20 prompts. In the other 7, the first answer already scored lowest.
