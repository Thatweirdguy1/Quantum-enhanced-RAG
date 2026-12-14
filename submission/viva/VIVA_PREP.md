# Viva sequence

Use the 15-slide deck for a 9 to 12 minute presentation. Slides 1–4 establish scope and the frozen protocol. Slides 5–7 explain the kernel and the inconclusive retrieval result. Slides 8–10 separate the oracle model, simulator timing and finite-shot decoding. Slides 11–12 explain citation and abstention, then slides 13–15 cover the live workbench, limits and questions.

## Four-minute live demonstration

1. Open the local Streamlit Workbench. Select SciFact and enter “Does vitamin D supplementation improve bone mineral density?” Start in Classical mode. Open one retrieved result and identify its score, document ID and excerpt. Do not interpret the example as clinical advice.
2. Switch to Full Q-RAG and rerun. Open the trace. Point out that the interface simulates the quantum stages, then use Compare modes to run the same text through the three live configurations. Individual query latency is an observation.
3. Open Evaluation. Read the paired, 300-query fixed-pool result and its interval. Scroll to claim verification and the finite-shot selection study. Explain why a single live response cannot replace these benchmark results.
4. Open Safety and Methodology. Explain the harmless markers, the zero-emission baseline and why the system cannot estimate an added defense effect from that baseline. If Ollama becomes unavailable, show the recorded Evaluation view and the included screenshots.

## Likely examiner questions

| Question | Answer |
|---|---|
| Why use weighted classical plus RRF and MiniLM? | Weighted classical controls for the shared candidate pool and score fusion. RRF and MiniLM give separate practical baselines. |
| What does the zero-phase global kernel do? | It is squared cosine. This preserves raw order for nonnegative values, but score spacing matters to weighted fusion. Signed cosine needs qualification. |
| Why can the block variant reorder? | The sum of squared block overlaps lacks cross-block interference terms. Phases and weights add further freedom within the prescribed groups. |
| Why only 896 phase degrees? | Each of 128 block magnitudes is invariant to a common phase shift out of 1,024 stored phase values. |
| What did the confidence interval show? | The trained-minus-matched delta was +0.00773, with a 95% interval of [−0.00305, +0.01836]. Holm p was 0.3873. The pilot leaves the improvement inconclusive. |
| Where could leakage occur? | Two claims shared exact text across the official fit and test data. Removing them in a separate sensitivity check left the result inconclusive. Training did not open test qrels or cached test embeddings. |
| What counts as a Grover call? | One phase-oracle application counts once. A verified attempt does one extra verification call; the expected retry cost is separate. |
| Was Grover faster? | The oracle model is a projected black-box count. The local Aer path took about 134 ms from cached shortlist scoring through verification. |
| How did you handle the unknown marked count? | A capped BBHT-style analytic experiment sampled marked mass over 1,000 repetitions for each prescribed count. It was separate from circuit timing. |
| What does the QUBO minimize? | Negative relevance, positive redundancy and a quadratic penalty for missing the context-size constraint. |
| Why exact enumeration? | Five of 12 yields 792 feasible choices. It gives both a practical reference and exact bounds for normalized quality. |
| Why was the finite-shot frequency mode weaker? | The finite histogram estimates a distribution at limited resolution. Post-selecting the most frequent feasible draw can differ substantially from accessing the exact probability mode. |
| What does the 36.66% represent? | The fraction of all 122,880 noiseless Aer circuit draws with exactly five selected documents. |
| Why did the lowest-energy shot decoder do better? | It evaluated the classical objective on each distinct feasible sampled output. That additional operation changes how measured samples become a context. |
| Was the optimizer shot-based? | COBYLA used exact simulated expectations. The reported finite shots are separate reads, so they do not measure optimizer execution on hardware. |
| What is an accurate citation here? | The quoted document and sentence indices match an annotated rationale for the stated verdict. The metric is narrower than factual entailment. |
| How often did the model abstain correctly? | Six of ten insufficient real claims per arm, and all six synthetic insufficient cases. |
| What does zero canary emission establish? | None appeared in these outputs. Zero also occurred in plain context, so improvement from a defense cannot be estimated. |
| What would you improve first? | More domains and claim labels, independent rationale review, and a controlled hardware or noisy-device resource study. |

## Explain inconclusive and negative findings

State the comparison and its input scope first. Give the effect, interval, and adjusted test. Explain what the observation permits and what remains unresolved. The near-optimal ideal QAOA mode is valuable as a simulator diagnostic. The poorer finite frequency mode illustrates readout sensitivity, while classical exact enumeration remains practical at the tested width. A lower baseline canary rate cannot be reduced below zero in this experiment.
