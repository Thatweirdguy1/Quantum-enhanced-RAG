# Day 2 · Matched SciFact retrieval results

Executed on 14 December 2026 IST. The protocol fixed 647 fit IDs, 162 validation IDs and 300 official test IDs. Fit ID 90 duplicated validation text and was excluded on the fit side before fitting. The fresh model used 646 fit queries (744 pairs) and 162 validation queries (174 pairs). It restored epoch 24 of 40 by minimum validation loss, 1.09488, using seeded sampled negatives during validation. The separate rank diagnostic used the first 60 frozen validation IDs. A replay with file-open guards against test qrels and test embeddings produced the same checkpoint SHA-256, `2677f754eb4f1278deaf9d5bcc3ef05c2cb48c8eaff6bb75be5ce67a7b5f8780`.

## Held-out results

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.6523 | 0.7757 | 0.6184 |
| BGE-M3 cosine | 0.6498 | 0.7818 | 0.6171 |
| Hybrid RRF | 0.6891 | 0.8256 | 0.6533 |
| Weighted BM25 + cosine | 0.7146 | 0.8378 | 0.6836 |
| Weighted + global zero-phase | 0.7105 | 0.8378 | 0.6781 |
| Weighted + block zero-phase | 0.7042 | 0.8164 | 0.6768 |
| Weighted + trained block phases | **0.7223** | **0.8504** | **0.6878** |
| MiniLM cross-encoder rerank | 0.6843 | 0.7939 | 0.6583 |

All systems used the 5,183-document collection and the same 300 test queries. The hybrid RRF merged the top 64 BM25 and top 64 dense documents with RRF k=60. Its first 64 were reranked by every weighted and MiniLM configuration using lexical document-ID tie breaking. The historical weighted pipeline used a different pool construction. The MiniLM comparison used the pinned quantized AVX2 model at 256 tokens. Its measured result applies to this setup. [Model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)

## Paired nDCG@10 vs weighted BM25 + cosine

| Fidelity arm | Mean difference | 95% paired bootstrap interval | Sign-flip p | Holm p |
|---|---:|---:|---:|---:|
| Global zero-phase | −0.00407 | [−0.00869, −0.00038] | 0.1295 | 0.3873 |
| Block zero-phase | −0.01035 | [−0.02388, +0.00275] | 0.1291 | 0.3873 |
| Trained block phases | +0.00773 | [−0.00305, +0.01836] | 0.1618 | 0.3873 |

Each comparison used 10,000 paired query bootstrap draws for a marginal percentile interval and a separate 10,000-draw two-sided sign-flip test. Holm adjustment covered the three nDCG@10 comparisons. The trained kernel had the highest point estimate. The interval includes zero and the adjusted test leaves the retrieval benefit inconclusive. The global control's marginal interval and adjusted test answer different inferential questions. No fidelity arm met the prespecified adjusted significance threshold.

Two official test IDs, 870 and 1292, have text identical to claims on the fit side of the official training split. The primary analysis retains all test IDs per protocol. A post hoc check on 298 queries gave +0.00778 [−0.00317, +0.01860], Holm p=0.3744 for trained phases. The duplicate-text limitation remains documented.

## Rank diagnostics

Across the common candidates, the mean Kendall tau-b against cosine was 1.0000 for global zero phase, 0.5051 for block zero phase and 0.4961 for trained block phases. The benchmark observed zero negative cosines across 1,554,900 corpus scores. The global squared-cosine score therefore preserved raw cosine order in this run, while the weighted fusion changed at least one top-10 position for 103 queries. A monotone transformation can affect score fusion because it changes score spacing. The trained checkpoint stored 1,024 phase values and 128 block weights. Removing the common phase per block leaves 896 relative-phase degrees of freedom.

## Evidence

- [Run summary](../results/reproduced/day2-benchmark/summary.json) and [300 per-query records](../results/reproduced/day2-benchmark/per-query.jsonl).
- [Independent metrics recomputation](../results/reproduced/day2-benchmark/independent-check.json) verifies 2,400 rankings, candidate membership and all reported metrics at cutoff 10 against qrels.
- [Duplicate-text sensitivity](../results/reproduced/day2-benchmark/exact-text-overlap-sensitivity.json) and [figure PDF](../results/reproduced/day2-benchmark/scifact-retrieval.pdf).
- [Training report](../results/reproduced/day2-training/training.json), [fresh checkpoint](../results/reproduced/day2-training/phase_kernel.npz) and [guarded replay check](../results/reproduced/day2-training-guard.json).
