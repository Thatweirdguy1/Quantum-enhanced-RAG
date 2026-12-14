# Changelog

## 2026-12-14

- Recovered original Q-RAG code and created the major-project working branch.
- Froze research protocol v1 and materialized disjoint SciFact query partitions.
- Ran the existing test suite, defensive audit, clean smoke benchmark, live browser retrieval and local answer smoke. Recorded newly generated evidence separately.

## Day 2 checkpoint and retrieval

- Fixed the trainer to use frozen official training and validation IDs, saved a fresh checkpoint, and verified it under an input guard.
- Ran eight configurations over 300 held-out SciFact queries, including a pinned local MiniLM reranker. Added paired inference, duplicate-text sensitivity and a measured results figure.

## Day 4

- Added structured local claim verification, gold sentence citation scoring, abstention checks and fixed benign marker ablations.
- Published the matched metrics, rationale review, updated GitHub overview, and screenshots from three live workbench views.

## Day 5

- Finalized the IEEE paper, university report, 15-slide viva presentation, reproduction guide and case-level evidence verifier.
- Rechecked all saved rankings, shot classifications, public generation metrics, and live demo navigation before packaging.
