# RAID test split

This detector was trained on RAID's train split. Its generators, domains and prompt shapes are therefore all seen data, and any score the benchmark returns is an upper bound on what it would do on an unfamiliar one. The project's own held-out set (eval/HELDOUT.md) uses generator families that produced no training data at all; that is the number to compare against other work.

Model mmbert-botest-v1-r7. Scored 6000 of 6000 documents in 6442s; 0 came back with no verdict, which for this set means they fall under the length floor. RAID keeps the labels, so there is no accuracy here to report: the distribution below is the whole of what this run can say.

Median score 0.993, mean 0.815.

| score | documents |
|---|---|
| 0.00 to 0.10 | 948 (15.8%) |
| 0.10 to 0.25 | 57 (0.9%) |
| 0.25 to 0.50 | 80 (1.3%) |
| 0.50 to 0.75 | 67 (1.1%) |
| 0.75 to 0.90 | 67 (1.1%) |
| 0.90 to 1.00 | 4781 (79.7%) |
