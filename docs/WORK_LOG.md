# Work log · 14 December 2026 IST

Recovered the original repository and verified historical file hashes again after execution. Inspected the live retrieval stack, generation client, test and audit entry points, cached inputs and the two local empirical manuscript variants. The first workbench launch failed because Streamlit was missing. Installed the declared Streamlit dependency, selected port 38417 after the first port was occupied, and reran the workbench. Verified Q-RAG and classical retrieval in a browser using the same SciFact query, five ranked passages per mode, different first results and a visible simulator label. Browser latency for that example was 1,830.4 ms for full Q-RAG and 26.6 ms for classical, excluding embedding and model loading. These are single-query UI observations.

| Command (local Python environment) | Exit and wall time |
|---|---|
| python -m pip check | 0, 1.02 s during the run, then 0 after Streamlit install |
| python -m pytest tests -q | 0, 16.81 s, 81 passed with one dependency deprecation warning |
| python -m scripts.run_experiment --quick --queries 40 --no-poison --out reproduced/day1-smoke.json | 0, 77.78 s, 120 rows |
| python -m scripts.security_audit --out results/reproduced/day1-audit.json | 0, 2.98 s, 16 passed, 8 not applicable |
| python -m scripts.freeze_scifact_split results/reproduced/scifact-split-v1.json | 0, 647/162/300 disjoint split, source hashes captured |
| Local OllamaGenerator synthetic answer smoke | 0, 5.80 s generation, returned amber with [1] |

[Full command output](../results/reproduced/day1-execution.log). The existing historical counts remain historical even where the current audit returned the same counts. The first clean benchmark excluded the optional disturbance arm. Prior outcomes were visible in the brief. The next implementation step is consuming the frozen manifest in training and evaluation without reading official test queries during training.

Independent cross-check completed after export. Extracted SciFact corpus, queries and both qrels matched the recovered ZIP byte for byte. Recall@10, MRR@10 and nDCG@10 recomputed from ranked document IDs and qrels matched all three JSON aggregates to 1e-12. A second split-write attempt was rejected and the existing manifest remained in place.

## Day 2 · Validation-isolated training and matched SciFact

Executed on 14 December IST at the user's direction. First training attempt exited 1 after finding an identical claim across the fit and validation subsets. The amended fit omitted one duplicate fit row, exited 0 in 31.8 s and retained the 162 frozen validation IDs. A guarded replay exited 0 in 30.0 s with identical checkpoint bytes. The benchmark exited 0 after about 600 s of elapsed wall time, including the CPU cross-encoder. No controlled runtime comparison was attempted. Independent metrics and candidate-pool validation passed for all 2,400 rankings. The test suite exited 0 with 83 passed and pip check found no broken requirements. Original result hashes and the historical checkpoint hash still match.

See [Day 2 results](DAY2_RESULTS.md), [reproduction commands](REPRODUCIBILITY.md), [source fingerprints](../results/reproduced/day2-source-sha256.txt), and [dependency versions](../results/reproduced/day2-environment.txt).

## Day 3

Ran five synthetic Grover reference cases plus 30 matched SciFact shortlists and 122,880 finite Aer shots for 30 QUBOs. Preserved the initial numerical precision check and independently recomputed feasible objective bounds and optimum-hit counts after rerunning in float64. All 84 tests passed. Redesigned and browser-checked the live Streamlit views, created corresponding Figma and Stitch designs, and sent Saksham the verified milestones from the authorized addresses. [Day 3 results and reproduction commands](DAY3_RESULTS.md).

## Day 4

Completed the 30-claim paired verification pilot and 36 benign local fixture calls. All 96 calls returned parseable verdicts. The assistant-led rationale sample covers 20 actual answers. All 84 current tests passed. Published sanitized metric records, the updated README, repository metadata and workbench screenshots. Sent Saksham the verified milestone by Gmail. [Day 4 methods and results](DAY4_RESULTS.md).

## Day 5 · Final verification

Independently rescored 2,400 rankings, verified 122,880 shot classifications and reconciled 96 public generation records. Browser verification covered live SciFact retrieval, CSV control, the three-mode comparison and the recorded Evaluation, Safety and Methodology views. Final LaTeX and PowerPoint files are in [the submission index](../submission/README.md). The public copies omit enrollment IDs. The identified university report is compiled separately for the group handoff.
