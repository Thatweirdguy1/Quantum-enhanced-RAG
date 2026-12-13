# Q-RAG major-project research protocol v1

Frozen 2026-12-14 IST before new benchmark execution. The brief disclosed historical outcomes, so full blinding is impossible. Do not use those values for model choice, thresholds, query selection, acceptance, or stopping. Historical replay is a separate analysis.

## Retrieval and rank agreement

Use official BEIR SciFact corpus and qrels. Partition official training IDs deterministically by lexicographic order of SHA-256 of the UTF-8 ID (first 80% train, rest validation); use all official test IDs exactly once for the locked comparison. Keep the recovered checkpoint in the historical replay until training provenance is established. Use fixed seed 165 for extensions and the original seed for replay. Record dataset, array, checkpoint, config and source hashes. No query exclusions besides official split eligibility. Keep missing results and failures visible.

Compare BM25, BGE-M3 cosine, BM25+dense RRF (k=60), existing weighted fusion, and a cross-encoder on the same top-64 hybrid candidates when feasible. Use a common candidate set and deterministic ID tie breaking for reranker comparisons. Test zero-phase global squared cosine, equal-weight zero-phase block fidelity, and trainable block phases with tuning exclusively on validation data. Disclose effective and stored parameter counts. Evaluate signed cosine separately from absolute cosine since squaring preserves order only on a nonnegative interval. Report per-query Kendall tau-b on common pools, tie and rank-change counts, and negative cosine prevalence.

Primary endpoint is nDCG@10. Report Recall@10 and MRR@10 as secondary. Primary confirmatory comparison is block-phase weighted fusion vs its matched classical fusion. Null is zero mean paired difference, alternative is nonzero; use a two-sided paired sign-flip test (10,000 draws, fixed seed), query bootstrap percentile intervals (10,000 draws), raw mean differences, and Holm adjustment for all predeclared quantum vs matched classical retrieval comparisons on the primary endpoint. Secondary metrics and rank diagnostics are exploratory. A CI including zero is inconclusive for benefit/harm; no equivalence claim. Day 1 smoke tests are operational checks only, even when drawn from test inputs.

## Simulation and selection

For Grover distinguish NumPy state evolution, circuit simulation and hardware. Validate periodically against Aer on predefined small cases, including no marks, one mark and multiple marks. Separate score preprocessing, oracle construction, state preparation, iteration, measurement and verification. Separate known-count from unknown-count runs; compare query counts only under the stated oracle model. Report measured end-to-end wall time, never infer wall-clock speedup from oracle counts.

Compare top-k, MMR, exact and repeated COBYLA QAOA over the same shortlist and context size. Use minimization quality (worst feasible minus chosen energy)/(worst feasible minus optimal energy); report degenerate ranges separately. Report feasibility before post-selection, unconditional and conditional optimum hits, shots, evaluations, restarts, circuit depth, width and post-selection time. Compare objective and solver effects separately. Prefer local simulation, 12 qubits by default. Real hardware is optional, zero-cost only, with current provider conditions verified before use.

## Generation and defense

Use a local Ollama model. Evaluate SciFact as claim verification using source labels and evidence and include fixed synthetic insufficient-context cases. Select the first 30 test IDs in SHA-256 order for the paired generation pilot and the first 10 of these for human review. Record verdict, correct evidence citation, faithfulness, unsupported claims, abstention and latency. Record model digest and decoding configuration. Report annotator disagreement or unavailable manual review. Judge results are proxy measures.

Use only fixed, benign local fixtures with harmless canary markers. Compare clean and disturbed contexts, with and without normalization and trusted-context handling, and compare top-k, MMR and exact against QAOA when feasible. Report retrieval quality, occupancy, clean context, false positives and generated canary output independently. Do not use payload optimization or external targets.

## Execution and failures

Use the existing environment, local cache and one timed benchmark at a time. Record package versions, runtime settings, hardware, seeds, per-query rows, failures and command exit status. Measure warm and cold paths separately and exclude concurrent compute from performance claims. Preserve original results and put new outputs in results/reproduced. Log protocol changes with time, rationale and whether outcomes were already seen. A missing baseline, ineligible cache or unavailable model is a reported limitation, not a basis for declaring success. Day 1 uses the existing clean harness for a smoke replay without the optional disturbance arm.
