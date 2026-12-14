# Q-RAG · Quantum-Enhanced Retrieval-Augmented Generation

A local research workbench for testing quantum-inspired retrieval and simulated quantum context selection against classical baselines. Built for the B.Tech CSE major project at Amity University Uttar Pradesh.

![Q-RAG Workbench showing a public SciFact query and its ranked source passages](docs/assets/workbench.png)

## What the experiments show

| Study | Measured result |
|---|---|
| [Matched SciFact retrieval](docs/DAY2_RESULTS.md) | 300 held-out queries. Trained block-weighted fusion scored 0.7223 nDCG@10 versus 0.7146 for matched weighted classical fusion. The adjusted comparison was inconclusive. |
| [Grover validation](docs/DAY3_RESULTS.md#grover) | NumPy and Aer probabilities agreed within 3.0 × 10⁻¹⁵. On already scored shortlists, one phase-oracle call gave 97.20% marked-state probability. Oracle counts and measured wall time are reported separately. |
| [QAOA selection](docs/DAY3_RESULTS.md#qaoa) | 30 matched contexts and 122,880 noiseless Aer shots. 36.66% of shots were feasible. Exact enumeration attained mean quality 1.0000, MMR 0.9852, and the ideal probability-mode QAOA decoder 0.9998. Finite-shot outcomes depend on the readout rule. |

| [Grounded SciFact verification](docs/DAY4_RESULTS.md) | 30 paired claims. Weighted classical ranked contexts produced 21 correct verdicts and trained block phases produced 20. Both abstained correctly on 6/10 insufficient-evidence claims. |

The workbench runs all quantum stages on classical simulators. These experiments do not establish a hardware speedup or a retrieval advantage.

![Evaluation tab displaying matched nDCG results, the paired interval and the simulator selection study](docs/assets/evaluation.png)

![Safety tab showing observed marker mentions for the local benign context controls](docs/assets/context-safety.png)

## Run the workbench

Use Python 3.11 or later and a local [Ollama](https://ollama.com/) daemon. The recorded runs used Python 3.13 and a local BGE-M3 embedding cache.

```bash
python -m pip install -r requirements.txt
ollama pull bge-m3
# Optional for the workbench answer-and-judge toggle
ollama pull qwen3.5
ollama pull deepseek-r1:8b
```

Download and extract the [BEIR SciFact corpus and retrieval qrels](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) under `data/scifact/`. That directory should contain `corpus.jsonl`, `queries.jsonl`, and `qrels/`. The frozen split manifest is tracked.

```bash
python -m scripts.train_kernel
python -m streamlit run qrag/workbench.py
python -m pytest tests -q
```

The first fit embeds the corpus and official training queries locally. Subsequent runs reuse the cache. The Workbench supports public SciFact queries or temporary TXT/PDF collections, source inspection, optional grounded answers, trace details and result export. The build includes a separate Safety view and an experimental FastAPI entry point described in [SECURITY.md](SECURITY.md).

## Reproduce the measurements

- [Frozen research protocol](docs/RESEARCH_PROTOCOL.md), [reproduction commands](docs/REPRODUCIBILITY.md), and [experiment registry](docs/EXPERIMENT_REGISTRY.md).
- [Historical reconciliation](docs/HISTORICAL_RECONCILIATION.md), [evidence register](FACTS.md), and [changelog](CHANGELOG.md).
- SciFact retrieval uses [BEIR](https://github.com/beir-cellar/beir); verification labels come from the upstream [SciFact release](https://github.com/allenai/scifact). Use the original datasets with their applicable terms. Local data, credentials, cached embeddings and model weights are excluded from version control.
- The three screenshots above come from the local Streamlit application using a public example. Editable [Figma mockups](https://www.figma.com/design/sl3KZE40UlZvjizUNQk3vB) and [Stitch concepts](https://stitch.withgoogle.com/projects/4632660433620017478) cover the administrator views.

## Project layout

| Path | Contents |
|---|---|
| `qrag/` | Retrieval, fidelity kernels, simulations, context selection, local generation and UI |
| `scripts/` | Training, evaluation, exports and tooling |
| `results/reproduced/` | Reproduced measurements and their provenance |
| `docs/` | Research methods, limitations and historical reconciliation |

Code is available under the [PolyForm Noncommercial License](LICENSE).

## Final submission package

The [submission index](submission/README.md) links the editable IEEE paper and university report, their PDFs, the 15-slide viva deck, and the reproduction and evidence guides. Use the [final research release](https://github.com/Thatweirdguy1/Quantum-enhanced-RAG/releases/tag/v1.0.0-research) for the checksummed public archive.
