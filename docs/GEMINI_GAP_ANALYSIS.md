# Gemini checklist reconciled against recovered code

The review identified implementation evidence missing from the literature review. The [implementation matrix](IMPLEMENTATION_MATRIX.md) covers the code and independent checks.

- **A · Classical baseline**. Real SciFact, BM25, dense FAISS, weighted fusion and metrics executed. RRF exists as a helper. Standalone baseline arms, cross-encoder and generation scores remain open.
- **B · Quantum-inspired scoring**. Global and block controls and learned phases exist. Review signed-cosine assumptions and rerun training without inspecting test queries.
- **C · Quantum search and selection**. Grover and QAOA statevector simulations, exact and MMR implementations recovered. Unknown-mark analysis, fixed-shot readout and matched selection comparisons remain open.
- **D · Defensive evaluation**. Local controls passed the recovered audit. A fixed benign generation-canary and trust-boundary ablation remains open.
- **E · Reproducibility**. Historical and new evidence are locatable by filename and hash. Smoke execution completed. Confirmatory benchmark, statistics, measured figures and empirical paper remain open.
