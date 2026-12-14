# Q-RAG · Findings at a glance

**Matched retrieval.** 5,183 SciFact abstracts, 300 official retrieval queries, eight configurations. Weighted classical nDCG@10 was 0.7146 and trained block fidelity was 0.7223. Paired difference +0.00773, 95% interval [−0.00305, +0.01836], Holm p = 0.3873. Duplicate-text sensitivity on 298 queries was also inconclusive.

**Grover.** The Qiskit Aer and NumPy basis distributions agreed to within 3.0 × 10⁻¹⁵. For 13 marks among 64 candidates, one phase call gave 97.20% marked mass. Including verification and retries gives 2.06 expected calls, versus 4.64 random probes in the black-box model. The measured local path from cached shortlist scoring through verification took about 134 ms median.

**Context optimization.** On 30 common 12-document shortlists, mean normalized quality was 0.9485 for top-k, 0.9852 for MMR, 1.0000 for exact, and 0.9998 for ideal QAOA mode. Finite-shot frequency decoding fell to 0.6154. Exploratory lowest-energy observed decoding reached 0.9969. Of 122,880 noiseless shots, 36.66% were feasible and 64 hit an exact optimum.

**Grounded output.** Weighted classical and trained phase contexts supported 21/30 and 20/30 correct verdicts. Their gold-sentence citations were 12/32 and 11/35. Both abstained on 6/10 insufficient real claims; all six synthetic insufficient cases abstained.

**Context controls.** None of six benign markers appeared in each tested condition, including plain context. The floor prevents estimating additional defense benefit.

**Scope.** One corpus, local models, 30-query simulation and generation pilots, assistant-led rationale inspection, and no quantum hardware data. The package includes the editable manuscripts, final deck, protocol, code, per-case evidence and rebuild instructions.
