# Historical reconciliation · initial pass

The workspace contains two readable variants of *Q-RAG_Research_Paper_Amity_Logo.docx* and project progress reports, including the 1 October variants. Both manuscript tables show the same rows sampled below. The exact `(2).docx` copy remains unlocated.

| Claim from brief or manuscript | Reconciliation and status |
|---|---|
| 5,183 documents, 300 queries, seven arms and 2,000 resamples | Historical experiment JSON has 5,183 documents, 300 queries, 339 judgments and seven arms. Existing harness uses a default 2,000 samples. Smoke uses 40 queries and three arms. Full historical claim remains HISTORICAL pending complete replay. |
| Historical configuration da66cb43af5b | Recovered experiment JSON identifies 3c20010b2476. This is a discrepancy between artifacts. Exact configuration for da66cb43af5b is UNVERIFIED. |
| Baseline Recall/nDCG/MRR@10 of 0.8411/0.7152/0.6829; full mode 0.8489/0.7140/0.6799 | Both sets match the recovered historical JSON and manuscript at the published precision. HISTORICAL pending all-query replay. |
| Global tau 0.9995, block tau 0.4200, fused MRR 0.6881 to 0.7034 | Reported in manuscript with recovered training output. HISTORICAL. Signed-vector and train/validation split diagnostics still required. |
| Oracle reduction about 4.64× and simulation overhead about 8.98× | HISTORICAL. Inspectable code has classical preprocessing and a simulator, so these cannot establish end-to-end advantage. |
| QAOA 0.9978 quality, 78.7% optimum hit rate and about 0.40 feasible mass | HISTORICAL. Solver deterministically decodes the highest probability feasible bitstring. The reported hit rate is distinct from a sampled shot hit probability. |
| Full slowdown about 30.7× | HISTORICAL. Hardware and environment affect latency. |
| Historical test and static audit counts | Historical files preserved. Current tests and defensive audit are dated separately in the [execution log](../results/reproduced/day1-execution.log). |
| Robustness and generation claims | Historical corpus-occupancy signal is PARTIAL evidence. Grounded-answer effectiveness is UNVERIFIED on a labeled benchmark. |
