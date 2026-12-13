# Experiment registry

| ID | Scope | Evidence |
|---|---|---|
| day1-smoke | 40 official test queries in existing loader order, three arms, config 3c20010b2476, historical cache, cleanliness check only | [JSON](../results/reproduced/day1-smoke.json), [120 per-query rows](../results/reproduced/day1-smoke.csv), [session log](../results/reproduced/day1-execution.log) |
| day1-generation | One synthetic grounding check, Qwen 3 4B Instruct via local Ollama, expected answer amber with citation [1] | [Answer and inputs](../results/reproduced/day1-generation.json) |
| day1-audit | Recovered defensive audit against the local repository and test transport | [Audit evidence](../results/reproduced/day1-audit.json) |
| day2-training | Fit using official training labels and frozen fit and validation IDs. Replay under test-input file-open guards reproduced the checkpoint. | [Training](../results/reproduced/day2-training/training.json), [guard](../results/reproduced/day2-training-guard.json) |
| day2-benchmark | 300 queries, eight arms, three paired primary comparisons | [Report](DAY2_RESULTS.md), [summary](../results/reproduced/day2-benchmark/summary.json), [independent check](../results/reproduced/day2-benchmark/independent-check.json) |
| day3-quantum | 30 matched SciFact contexts, five synthetic Grover checks and 122,880 noiseless Aer shots | [Report](DAY3_RESULTS.md), [summary](../results/reproduced/day3-quantum/summary.json) |
| day4-grounding | 30 paired SciFact claims and 36 fixed local context fixtures | [Report](DAY4_RESULTS.md), [summary](../results/reproduced/day4-grounding/summary.json), [per-case metrics](../results/reproduced/day4-grounding/metrics.json) |

[Protocol v1 partition](../results/reproduced/scifact-split-v1.json) fixes 647 fit, 162 validation and 300 test queries by ID. It also fixes the 30-query generation pilot and 10-query manual review sample. Matched retrieval execution is recorded above.
