# Day 3 · Quantum validation and context selection

Executed 14 December 2026 IST. Used the 30 test IDs fixed for the protocol pilot and the top 12 candidates from the Day 2 trained block-phase ranking for each context problem. Recomputed and verified each complete 64-candidate source ranking. The document embeddings and relevance scores were common to all solvers. Select 5 of 12 with redundancy coefficient 0.55 and cardinality penalty 1.5. Exact enumeration scored all 792 feasible sets per query. An independent implementation recomputed all feasible energy bounds and checked the classification of every saved shot count. An initial float32 cosine-matrix run failed the independent numerical tolerance and was retained as a diagnostic. The reported run constructed the similarities and objective in float64.

## Grover

Qiskit Aer and the NumPy amplitude model agreed within 3.00e-15 in basis-state probability across 30 retrieval shortlists and five synthetic checks including zero, one, multiple and all marked states. On the 64-candidate shortlists with 13 marks, one phase-oracle call gave 97.20% marked-state probability. Counting a verification call per attempt and retrying independently yields 2.06 expected total calls. A random classical probe without replacement needs 4.64 calls in expectation under the same black-box mark model. The pre-scored deterministic classical baseline can instead read the scores and take their argmax. That selects the highest score, whereas Grover returns a marked item.

| Measured stage | Median ms |
|---|---:|
| Recompute classical scores on the fixed shortlist | 34.134 |
| Threshold and identify marked indices | 0.206 |
| Construct oracle circuit on host | 1.422 |
| Construct state-preparation circuit on host | 0.061 |
| Construct diffuser and assemble iterations | 0.498 |
| Aer transpilation | 92.573 |
| Aer statevector execution, including physical gates in the simulation | 2.331 |
| Probability readout | 0.080 |
| Sample and verify, respectively | 0.097 / 0.015 |
| Measured score-to-verification path | 133.967 |
| Direct argmax once scores are available | 0.009 |

The measured path starts from the already retrieved shortlist and uses cached embeddings. It excludes corpus loading, query embedding, candidate retrieval and answer generation. On hardware the oracle would still require the mark predicate. These are local wall-clock observations, not quantum hardware measurements. [Aer documentation](https://qiskit.github.io/qiskit-aer/tutorials/1_aersimulator.html)

The capped unknown-count analytic check ran 1,000 repetitions each with 0, 1, 4 and 13 marks. Including verification, the mean call counts were 118.884, 12.268, 5.885 and 3.122, respectively. All nonzero-mark cases returned a verified mark within 32 attempts in these trials. The no-mark trials reached the cap without a hit. This BBHT-style check draws from the analytical marked mass rather than timing a quantum circuit. [Boyer, Brassard, Høyer and Tapp](https://arxiv.org/abs/quant-ph/9605034)

## QAOA

| Solver or readout rule | Mean normalized quality | Exact optimum rate | Relevant-document recall |
|---|---:|---:|---:|
| Top-k relevance | 0.9485 | 26.7% | 0.750 |
| Greedy MMR | 0.9852 | 36.7% | 0.750 |
| Exact enumeration | 1.0000 | 100% | 0.750 |
| QAOA, exact probability mode among feasible states | 0.9998 | 93.3% | 0.717 |
| QAOA, most frequent feasible state in Aer shots | 0.6154 | 0% | 0.417 |
| QAOA, lowest-energy feasible state observed in Aer shots | 0.9969 | 86.7% | — |

The last row is an exploratory classical decoder over the same measured samples. It evaluates the objective of each distinct feasible observed output and chooses the lowest-energy sample. Its quality is conditional on finding a feasible sample. Every query had feasible shots. This is distinct from the finite-shot frequency-mode rule and from the probability-mode rule computed with access to an ideal statevector.

At circuit depth 38 and width 12, each query used 3 COBYLA restarts and a median of 360 exact simulated objective evaluations. The 4,096 Aer shots per query were additional and were used only for readout. Hardware-shot costs for optimizer evaluations were not measured. Of **122,880** noiseless Aer shots, **45,047 (36.66%)** were feasible and **64 (0.0521% of all shots, 0.1421% of feasible shots)** hit an exact optimum. Pooled observed costs were 2.73 shots per feasible hit and 1,920 per optimum hit. These pooled rates do not predict a uniform per-query cost.

Median classical selection times were 0.068 ms top-k, 0.095 ms MMR and 17.713 ms exact. QAOA used 1,013.834 ms for optimization and ideal decoding. Finite-shot circuit transpilation, Aer execution/count readout and frequency-mode post-selection added median stages of 128.598 ms, 29.083 ms and 0.820 ms, respectively. Energy-scored exploratory decoding was computed offline. It has no controlled timing estimate. These runs show an objective and readout trade-off; they establish neither device performance nor retrieval advantage. The 30-query pilot is a descriptive subset of SciFact.

## Reproduction

From the project root, with the Day 2 artifacts in place:

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
.venv/Scripts/python.exe -m scripts.benchmark_quantum results/reproduced/day3-quantum-replay
.venv/Scripts/python.exe scripts/summarize_quantum.py results/reproduced/day3-quantum-replay
.venv/Scripts/python.exe -m pytest tests -q
```

[Machine-readable summary](../results/reproduced/day3-quantum/summary.json) · [Per-query QUBOs, selected documents and raw counts](../results/reproduced/day3-quantum/quantum.json)

## Administrator demonstration and updates

The five live views share a dark graphite and sea-glass theme, with a light theme toggle. The evaluation tab shows the Day 2 matched results and Day 3 simulated selection separately from recovered historical evidence. Browser checks visited every tab, completed live retrieval, and confirmed the theme switch retained the retrieval results.

[Figma editable screens](https://www.figma.com/design/sl3KZE40UlZvjizUNQk3vB) · [Google Stitch project](https://stitch.withgoogle.com/projects/4632660433620017478) · [Local demo](http://127.0.0.1:38418/)

Sent Saksham a kickoff from personal Gmail and the redesign and verified benchmark updates from the Amity Outlook mailbox. A daily device-local check sends only new verified milestones through the submission window.

The optimized-circuit replay also checked all 30 actual fitted QAOA circuits against the NumPy statevectors. Maximum absolute basis-state probability discrepancy was 1.37e-16. The exact distributions predicted 61.33 optimum draws in aggregate, compared with 64 observed. [Optimized-circuit cross-check](../results/reproduced/day3-quantum/optimized-aer-crosscheck.json)
